package edu.cs152.roomscout

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.StatFs
import com.google.ar.core.Camera
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.CameraIntrinsics
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.ImageMetadata
import com.google.ar.core.Plane
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import edu.cs152.roomscout.core.*
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/** What one camera frame told us, kept until we know whether it is the best of its 0.2 s window. */
private class Pending(
    val c: Candidate, val picture: Picture, val k: Intrinsics, val exposureNs: Long, val iso: Int, val focus: Float,
    val skewNs: Long, val depth: Depth?, val depthK: Intrinsics?, val depthPose: CamPose?, val camT: Long, val wide: Wide?,
)

/** An ultra-wide picture taken (almost) at the same moment as the main one. */
private class Wide(val picture: Picture, val timeNs: Long, val exposureNs: Long?, val iso: Int?, val focus: Float?)

/**
 * The imperative shell around the pure core: it owns ARCore, the sensors and the files. Frames arrive on the GL thread;
 * map updates and advice run on one background thread, so `map` is only ever replaced there.
 */
class Engine(private val ctx: Context, private val root: File) : SensorEventListener {
    private val sensors = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val mapper = Executors.newSingleThreadExecutor()
    private val feeder = Executors.newSingleThreadExecutor()
    private val feeding = AtomicBoolean(false)
    private val feedingWide = AtomicBoolean(false)
    val live = LiveFeed()
    val liveWide = LiveFeed()

    @Volatile var map = RoomMap()
        private set
    @Volatile var pose: CamPose? = null
        private set
    @Volatile var advice: Advice? = null
        private set
    @Volatile var recording: Recording? = null
        private set
    @Volatile var tracking = "STOPPED"
        private set
    @Volatile var reason = "NONE"
        private set
    @Volatile var blurPx = 0f
        private set
    @Volatile var keyframes = 0
        private set
    @Volatile var skipped = 0
        private set
    @Volatile private var exposureNs = 0L
    @Volatile private var iso = 0
    @Volatile private var focus = 0f
    @Volatile private var gyro = 0f
    @Volatile private var speed = 0f
    @Volatile private var fps = 0f
    @Volatile private var k: Intrinsics? = null
    @Volatile private var info: Map<String, Any?> = emptyMap()
    @Volatile private var message: String? = null
    @Volatile private var messageTarget: V3? = null
    @Volatile private var messageUntil = 0L

    @Volatile private var lastT = 0L
    @Volatile private var arT = 0L
    @Volatile private var smoothBlur = 0f
    @Volatile private var draws = 0L
    private var lastLive = 0L
    private var lastAdvice = 0L
    private var lastFloor = 0L
    private var lastState = 0L
    private var lastDepthT = 0L
    private var windowStart = 0L
    private var best: Pending? = null
    private var lastSaved: CamPose? = null
    private val spare = ArrayDeque<ByteArray>()
    private val spareWide = ArrayDeque<ByteArray>()
    private val recent = ArrayDeque<Pair<Long, CamPose>>()
    private val wides = ArrayDeque<Image>()                  // the last few ultra-wide pictures, newest last
    private var lastWideLive = 0L
    @Volatile private var wideSize: android.util.Size? = null
    @Volatile private var wideLens: Map<String, Any?>? = null
    @Volatile private var wideExp: Triple<Long?, Int?, Float?> = Triple(null, null, null)
    @Volatile private var wideSeen = 0L
    @Volatile var trouble: String? = null
        private set

    // ---- session ------------------------------------------------------------------------------------------------
    fun configure(session: Session) {
        val filter = CameraConfigFilter(session).setFacingDirection(CameraConfig.FacingDirection.BACK)
        val all = session.getSupportedCameraConfigs(filter)
        // The biggest picture ARCore can hand over while tracking; with equal sizes prefer the faster one.
        val pick = all.maxWithOrNull(
            compareBy({ it.imageSize.width * it.imageSize.height }, { it.fpsRange.upper })
        ) ?: session.cameraConfig
        session.cameraConfig = pick
        session.configure(Config(session).apply {
            // ARCore's fixed focus sits at 1 m on this phone: with its large sensor, walls 3-5 m away would be about 4 px
            // out of focus. Autofocus changes the lens by under 1%, and every frame records the focus it had.
            focusMode = Config.FocusMode.AUTO
            lightEstimationMode = Config.LightEstimationMode.DISABLED
            planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            depthMode = if (session.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY)) Config.DepthMode.RAW_DEPTH_ONLY
            else Config.DepthMode.DISABLED
        })
        info = describe(session, all)
    }

    private fun describe(session: Session, all: List<CameraConfig>): Map<String, Any?> {
        val c = session.cameraConfig
        val ch = runCatching {
            (ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager).getCameraCharacteristics(c.cameraId)
        }.getOrNull()
        val lens = ch?.let {
            val array = it.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
            val phys = it.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            mapOf(
                "focal_mm" to it.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS),
                "apertures" to it.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES),
                "intrinsic_calibration" to it.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
                "distortion" to it.get(CameraCharacteristics.LENS_DISTORTION),
                "active_array" to array?.let { a -> listOf(a.width(), a.height()) },
                "sensor_mm" to phys?.let { p -> listOf(p.width, p.height) },
                "sensor_orientation" to it.get(CameraCharacteristics.SENSOR_ORIENTATION),
                "timestamp_source" to it.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE),
            )
        }
        val size = { s: android.util.Size -> listOf(s.width, s.height) }
        return mapOf(
            "app" to "roomscout 0.1", "phone" to "${Build.MANUFACTURER} ${Build.MODEL}", "android" to Build.VERSION.RELEASE,
            "picture" to size(c.imageSize), "texture" to size(c.textureSize),
            "fps_range" to listOf(c.fpsRange.lower, c.fpsRange.upper),
            "depth" to (session.config.depthMode != Config.DepthMode.DISABLED),
            "choices" to all.map { mapOf("picture" to size(it.imageSize), "fps" to it.fpsRange.upper) },
            "pose_axes" to "OpenGL camera (+x right, +y up, looks along -z) of the LANDSCAPE sensor picture; world +y up, metres",
            "lens" to lens,
        )
    }

    fun resume() {
        val h = android.os.Handler(android.os.Looper.getMainLooper())
        for (type in intArrayOf(Sensor.TYPE_GYROSCOPE, Sensor.TYPE_ACCELEROMETER))
            sensors.getDefaultSensor(type)?.let { sensors.registerListener(this, it, 5_000, h) }      // 200 per second
    }

    fun pause() = sensors.unregisterListener(this)

    // ---- the ultra-wide lens (camera thread) ----------------------------------------------------------------------
    fun wideStatus(size: android.util.Size?, lens: Map<String, Any?>?) {
        wideSize = size
        wideLens = lens
        trouble = null
    }

    fun wideExposure(ns: Long?, iso: Int?, focus: Float?) { wideExp = Triple(ns, iso, focus) }
    fun problem(why: String) { trouble = why }
    fun wideOn() = wideSize != null && System.currentTimeMillis() - wideSeen < 1500

    fun onWide(img: Image) {
        wideSeen = System.currentTimeMillis()
        val t = img.timestamp
        if (liveWide.wanted() && t - lastWideLive > 200_000_000L && feedingWide.compareAndSet(false, true)) {
            lastWideLive = t
            val small = toNv21(img, maxOf(1, img.width / 640), null)
            try {
                feeder.execute { runCatching { liveWide.publish(small.jpeg(55)) }; feedingWide.set(false) }
            } catch (e: RejectedExecutionException) { feedingWide.set(false) }
        }
        synchronized(wides) {
            wides.addLast(img)
            while (wides.size > 9) wides.removeFirst().close()      // ARCore hands its picture over up to ~0.2 s later
        }
    }

    fun dropWide() = synchronized(wides) { while (wides.isNotEmpty()) wides.removeFirst().close() }

    /** The ultra-wide picture closest in time to a main picture (at most 50 ms apart), copied. */
    private fun wideAt(camT: Long): Wide? = synchronized(wides) {
        val img = wides.minByOrNull { kotlin.math.abs(it.timestamp - camT) } ?: return@synchronized null
        if (kotlin.math.abs(img.timestamp - camT) > 50_000_000L) return@synchronized null
        runCatching {
            val e = wideExp
            Wide(toNv21(img, 1, synchronized(spareWide) { spareWide.removeFirstOrNull() }), img.timestamp, e.first, e.second, e.third)
        }.getOrNull()
    }

    override fun onAccuracyChanged(s: Sensor?, a: Int) = Unit
    override fun onSensorChanged(e: SensorEvent) {
        val v = e.values
        if (e.sensor.type == Sensor.TYPE_GYROSCOPE) gyro = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        recording?.imu("${if (e.sensor.type == Sensor.TYPE_GYROSCOPE) "gyro" else "accel"},${e.timestamp},${v[0]},${v[1]},${v[2]}\n")
    }

    // ---- recording ----------------------------------------------------------------------------------------------
    @Synchronized
    fun start() {
        if (recording != null) return
        keyframes = 0
        skipped = 0
        lastSaved = null
        best = null
        mapper.execute { map = RoomMap(floorY = map.floorY) }
        recording = Recording(root, info + mapOf("wide" to wideLens, "wide_picture" to wideSize?.let { listOf(it.width, it.height) }))
    }

    @Synchronized
    fun stop() {
        val r = recording ?: return
        recording = null
        Thread { r.close() }.start()
    }

    fun say(text: String?, target: V3?) {
        message = text?.take(160)
        messageTarget = target
        messageUntil = System.currentTimeMillis() + 15_000
        recording?.event(mapOf("type" to "say", "text" to text))
    }

    // ---- every camera frame (GL thread) --------------------------------------------------------------------------
    fun onFrame(session: Session, frame: Frame) {
        // The camera's own clock: ARCore's frame.timestamp can repeat or creep while the same picture is shown again.
        arT = frame.timestamp
        val t = frame.androidCameraTimestamp.takeIf { it != 0L } ?: frame.timestamp
        draws++
        if (t == 0L || t == lastT) return
        val dt = if (lastT == 0L) 0f else (t - lastT) / 1e9f
        lastT = t
        if (dt > 0.002f) fps = if (fps == 0f) 1f / dt else fps * 0.9f + 0.1f / dt
        val cam = frame.camera
        tracking = cam.trackingState.name
        reason = cam.trackingFailureReason.name
        val lens = cam.imageIntrinsics.toCore()
        k = lens
        runCatching { frame.imageMetadata }.getOrNull()?.let { m ->
            exposureNs = opt { m.getLong(ImageMetadata.SENSOR_EXPOSURE_TIME) } ?: exposureNs
            iso = opt { m.getInt(ImageMetadata.SENSOR_SENSITIVITY) } ?: iso
            focus = opt { m.getFloat(ImageMetadata.LENS_FOCUS_DISTANCE) } ?: focus
        }
        val skew = opt { frame.imageMetadata.getLong(ImageMetadata.SENSOR_ROLLING_SHUTTER_SKEW) } ?: 0L
        blurPx = blurPixels(gyro, exposureNs / 1e9f, lens.fx)
        smoothBlur += (blurPx - smoothBlur) * minOf(1f, dt / 0.5f)
        val p = if (cam.trackingState == TrackingState.TRACKING) cam.toCore() else null
        pose?.let { old -> if (p != null && dt > 0f) speed = speed * 0.8f + 0.2f * (p.p - old.p).length() / dt }
        pose = p
        if (p != null) {
            recent.addLast(t to p)
            while (recent.size > 90) recent.removeFirst()
        }
        val rec = recording
        rec?.pose(csv(t, frame.androidCameraTimestamp, p))
        picture(frame, cam, t, p, lens, skew, rec)
        val now = System.currentTimeMillis()
        if (now - lastFloor > 1000) { lastFloor = now; floor(session) }
        if (rec != null && p != null) mapper.execute { map = map.withPosition(p.p) }
        if (now - lastAdvice > 250) { lastAdvice = now; mapper.execute { advice = think(p, now) } }
        if (rec != null && now - lastState > 1000) { lastState = now; rec.event(mapOf("type" to "state", "t" to t) + state()) }
    }

    private fun think(p: CamPose?, now: Long): Advice =
        if (recording == null) Advice(Kind.SCOUT, message?.takeIf { now < messageUntil } ?: "Tap the red button to start.")
        else advise(map, Now(p != null, p, smoothBlur, exposureNs / 1e6f, iso, message?.takeIf { now < messageUntil }, messageTarget))

    /** Live picture for the PC, and the best picture of each 0.2 s window for the recording. */
    private fun picture(frame: Frame, cam: Camera, t: Long, p: CamPose?, lens: Intrinsics, skew: Long, rec: Recording?) {
        val wantLive = live.wanted() && t - lastLive > 100_000_000L && feeding.compareAndSet(false, true)
        val wantFrame = rec != null && p != null
        if (wantLive || wantFrame) {
            val img = runCatching { frame.acquireCameraImage() }.getOrNull()
            if (img == null) {
                if (wantLive) feeding.set(false)
            } else img.use { image ->
                if (wantLive) { lastLive = t; feed(image) }
                if (wantFrame) consider(frame, cam, image, t, p!!, lens, skew)
            }
        }
        if (rec == null) { best?.let { recycle(it) }; best = null; windowStart = t; return }
        if (windowOver(windowStart, t)) {
            windowStart = t
            best?.let { if (movedEnough(lastSaved, it.c.pose)) keep(rec, it) else recycle(it) }
            best = null
        }
    }

    private fun feed(image: Image) {
        val step = maxOf(1, image.width / 960)
        val small = toNv21(image, step, null)
        try {
            feeder.execute { runCatching { live.publish(small.jpeg(60)) }; feeding.set(false) }
        } catch (e: RejectedExecutionException) {
            feeding.set(false)
        }
    }

    private fun consider(frame: Frame, cam: Camera, image: Image, t: Long, p: CamPose, lens: Intrinsics, skew: Long) {
        val (grey, w, h) = smallGrey(image, 8)
        val c = Candidate(t, blurPx, sharpness(grey, w, h), p)
        val old = best
        if (!better(old?.c, c)) return
        val depth = grabDepth(frame)
        val picture = toNv21(image, 1, synchronized(spare) { spare.removeFirstOrNull() })
        val camT = frame.androidCameraTimestamp
        val depthPose = depth?.let { d -> recent.minByOrNull { kotlin.math.abs(it.first - d.timeNs) }?.second }
        best = Pending(c, picture, lens, exposureNs, iso, focus, skew, depth ?: old?.depth,
            if (depth != null) cam.textureIntrinsics.toCore().scaledTo(depth.width, depth.height) else old?.depthK,
            if (depth != null) depthPose else old?.depthPose, camT, wideAt(camT))
        old?.let { recycle(it) }
    }

    private fun grabDepth(frame: Frame): Depth? = runCatching {
        frame.acquireRawDepthImage16Bits().use { d ->
            if (d.timestamp == lastDepthT) null
            else frame.acquireRawDepthConfidenceImage().use { c -> lastDepthT = d.timestamp; readDepth(d, c) }
        }
    }.getOrNull()

    private fun keep(rec: Recording, f: Pending) {
        val n = keyframes + 1
        val name = String.format(Locale.US, "f%05d", n)
        val c = f.c
        val ok = rec.save {
            f.picture.saveJpeg(File(rec.dir, "$name.jpg"))
            f.depth?.save(File(rec.dir, "$name.d16"))
            f.wide?.picture?.saveJpeg(File(rec.dir, "${name}w.jpg"))
            rec.event(mapOf(
                "type" to "frame", "i" to n, "name" to "$name.jpg", "t" to c.timeNs, "pose" to c.pose.list(),
                "k" to f.k.list(), "exposure_ns" to f.exposureNs, "iso" to f.iso, "focus_diopters" to f.focus,
                "skew_ns" to f.skewNs, "blur_px" to c.blurPx, "sharp" to c.sharp,
                "t_cam" to f.camT,
                "wide" to f.wide?.let { w -> mapOf("name" to "${name}w.jpg", "t_cam" to w.timeNs, "dt_ms" to (w.timeNs - f.camT) / 1e6,
                    "size" to listOf(w.picture.width, w.picture.height), "exposure_ns" to w.exposureNs, "iso" to w.iso, "focus_diopters" to w.focus) },
                "depth" to f.depth?.let { "$name.d16" }, "depth_k" to f.depthK?.list(), "depth_pose" to f.depthPose?.list(),
            ))
            recycle(f)
        }
        if (!ok) { skipped++; recycle(f); return }
        keyframes = n
        lastSaved = c.pose
        val points = f.depth?.let { d -> points(d, f.depthK!!, f.depthPose ?: c.pose) } ?: emptyList()
        mapper.execute { map = map.withPoints(points).withView(c.pose.p, c.pose.forward) }
    }

    private fun points(d: Depth, dk: Intrinsics, p: CamPose): List<V3> = buildList {
        for (v in 0 until d.height step 3) for (u in 0 until d.width step 3) {
            val i = v * d.width + u
            val z = d.metres(i)
            if (z in 0.3f..5f && d.confidence(i) >= 100) add(backproject(dk, p, u + 0.5f, v + 0.5f, z))
        }
    }

    private fun recycle(f: Pending) {
        synchronized(spare) { if (spare.size < 6) spare.addLast(f.picture.nv21) }
        f.wide?.let { w -> synchronized(spareWide) { if (spareWide.size < 6) spareWide.addLast(w.picture.nv21) } }
    }

    /** The lowest big flat surface that faces up is the floor. */
    private fun floor(session: Session) {
        val y = session.getAllTrackables(Plane::class.java).filter {
            it.trackingState == TrackingState.TRACKING && it.subsumedBy == null &&
                it.type == Plane.Type.HORIZONTAL_UPWARD_FACING && it.extentX * it.extentZ > 0.6f
        }.minOfOrNull { it.centerPose.ty() } ?: return
        mapper.execute { if (kotlin.math.abs(map.floorY - y) > 0.03f) map = map.copy(floorY = y) }
    }

    // ---- what the PC reads -----------------------------------------------------------------------------------------
    fun warm(): Boolean = thermal() >= 2
    private fun thermal(): Int = if (Build.VERSION.SDK_INT >= 29)
        (ctx.getSystemService(Context.POWER_SERVICE) as PowerManager).currentThermalStatus else 0

    fun state(): Map<String, Any?> {
        val p = pose
        val m = map
        val cov = m.coverage()
        val a = advice
        return mapOf(
            "app" to "roomscout", "version" to "0.1", "recording" to (recording != null), "session" to recording?.id,
            "tracking" to tracking, "reason" to reason, "pose" to p?.list(), "heading" to p?.let { headingDeg(it.forward) },
            "speed_mps" to speed, "turn_dps" to Math.toDegrees(gyro.toDouble()), "blur_px" to blurPx,
            "exposure_ms" to exposureNs / 1e6, "iso" to iso, "focus_diopters" to focus, "keyframes" to keyframes,
            "skipped" to skipped, "events" to (recording?.count() ?: 0), "walked_m" to m.walked(), "floor_y" to m.floorY,
            "coverage" to mapOf("walls" to cov.walls, "good" to cov.good, "weak" to cov.weak, "percent" to cov.percent),
            "advice" to a?.let { mapOf("kind" to it.kind.name, "text" to it.text, "target" to it.target, "turn" to it.turn, "metres" to it.metres) },
            "intrinsics" to k?.let { mapOf("fx" to it.fx, "fy" to it.fy, "cx" to it.cx, "cy" to it.cy, "w" to it.width, "h" to it.height) },
            "t_cam" to lastT, "t_ar" to arT, "draws" to draws, "fps" to fps, "thermal" to thermal(), "trouble" to trouble,
            "wide" to mapOf("on" to wideOn(), "size" to wideSize?.let { listOf(it.width, it.height) }, "exposure_ms" to wideExp.first?.let { it / 1e6 }, "iso" to wideExp.second),
            "battery" to (ctx.getSystemService(Context.BATTERY_SERVICE) as BatteryManager).getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY),
            "free_gb" to StatFs(root.path).availableBytes / 1e9,
        )
    }

    fun mapJson(): Map<String, Any?> {
        val m = map
        val p = pose
        val walls = m.wall.indices.filter { m.isWall(it) }.map { listOf(it % SIZE, it / SIZE, m.cover(it).ordinal) }
        val floor = m.floor.indices.filter { m.floor[it] >= 3 && !m.isWall(it) }.map { listOf(it % SIZE, it / SIZE) }
        return mapOf(
            "cell" to CELL, "size" to SIZE, "walls" to walls, "floor" to floor, "path" to m.path.map { listOf(it.x, it.z) },
            "pose" to p?.let { listOf(it.p.x, it.p.z, headingDeg(it.forward)) },
            "target" to advice?.target?.let { listOf(it.x, it.z) },
        )
    }

    fun sessions(): List<Map<String, Any?>> = (root.listFiles() ?: emptyArray()).filter { it.isDirectory && safeName(it.name) }
        .sortedBy { it.name }.map { d -> mapOf("id" to d.name, "files" to (d.list()?.size ?: 0)) }

    fun folder(id: String): File? = if (safeName(id)) File(root, id).takeIf { it.isDirectory } else null

    private fun csv(t: Long, camT: Long, p: CamPose?): String = if (p == null) "$t,$camT,,,,,,,,$tracking,$exposureNs,$iso,$focus\n"
    else "$t,$camT,${p.p.x},${p.p.y},${p.p.z},${p.qx},${p.qy},${p.qz},${p.qw},$tracking,$exposureNs,$iso,$focus\n"
}

private fun <T> opt(f: () -> T): T? = runCatching(f).getOrNull()
private fun CamPose.list() = listOf(p.x, p.y, p.z, qx, qy, qz, qw)
private fun Intrinsics.list() = listOf(fx, fy, cx, cy, width, height)
private fun Camera.toCore(): CamPose = pose.let { CamPose(V3(it.tx(), it.ty(), it.tz()), it.qx(), it.qy(), it.qz(), it.qw()) }
private fun CameraIntrinsics.toCore(): Intrinsics {
    val f = focalLength
    val c = principalPoint
    val d = imageDimensions
    return Intrinsics(f[0], f[1], c[0], c[1], d[0], d[1])
}
