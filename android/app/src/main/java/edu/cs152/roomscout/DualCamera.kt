package edu.cs152.roomscout

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import com.google.ar.core.Session
import java.util.concurrent.Executor

/**
 * Both lenses at once. ARCore tracks with the main lens through a shared camera; the ultra-wide lens of the same back
 * camera delivers its own pictures beside it. If the phone refuses a picture size, the next smaller one is tried, and
 * finally the main lens alone, so the app always works.
 */
class DualCamera(ctx: Context, private val session: Session, private val engine: Engine) {
    private val shared = session.sharedCamera
    private val id = session.cameraConfig.cameraId
    private val manager = ctx.getSystemService(Context.CAMERA_SERVICE) as CameraManager
    private val thread = HandlerThread("cameras").apply { start() }
    private val handler = Handler(thread.looper)
    private val onHandler = Executor { handler.post(it) }
    private val wideId: String? = findWide()
    private var options: List<Size?> = sizes()
    private var device: CameraDevice? = null
    private var capture: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var opening = false
    @Volatile private var closed = false

    @Volatile
    var active = false
        private set

    /** The physical lens with the widest view, if it is clearly wider than the main one. */
    private fun findWide(): String? = runCatching {
        fun view(c: CameraCharacteristics): Float {
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)!!.min()
            return c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)!!.width / f
        }
        val main = manager.getCameraCharacteristics(id)
        main.physicalCameraIds.map { it to view(manager.getCameraCharacteristics(it)) }
            .filter { it.second > view(main) * 1.25f }.maxByOrNull { it.second }?.first
    }.getOrNull()

    private fun sizes(): List<Size?> {
        val w = wideId ?: return listOf(null)
        val have = manager.getCameraCharacteristics(w).get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?.getOutputSizes(ImageFormat.YUV_420_888)?.toSet() ?: emptySet()
        val want = listOf(Size(1920, 1440), Size(1920, 1080), Size(1440, 1080), Size(1280, 960), Size(1280, 720), Size(640, 480))
        return want.filter { it in have } + null
    }

    fun open(texture: Int) {
        if (opening || active || closed) return
        opening = true
        session.setCameraTextureName(texture)
        handler.post(::openDevice)
    }

    @SuppressLint("MissingPermission")                        // the activity asked for it before creating the session
    private fun openDevice() {
        try {
            manager.openCamera(id, shared.createARDeviceStateCallback(deviceState, handler), handler)
        } catch (e: Exception) {
            fail("camera: ${e.javaClass.simpleName}")
        }
    }

    private val deviceState = object : CameraDevice.StateCallback() {
        override fun onOpened(c: CameraDevice) {
            device = c
            next()
        }

        override fun onDisconnected(c: CameraDevice) = fail("another app took the camera")
        override fun onError(c: CameraDevice, error: Int) = fail("camera error $error")
    }

    /** Try the next picture size for the ultra-wide lens. */
    private fun next() {
        val d = device ?: return
        val size = options.firstOrNull()
        options = options.drop(1)
        reader?.close()
        reader = size?.let {
            ImageReader.newInstance(it.width, it.height, ImageFormat.YUV_420_888, 12).apply {
                setOnImageAvailableListener({ r -> runCatching { r.acquireNextImage() }.getOrNull()?.let(engine::onWide) }, handler)
            }
        }
        try {
            shared.setAppSurfaces(id, listOfNotNull(reader?.surface))
            val outputs = shared.arCoreSurfaces.map { OutputConfiguration(it) } +
                listOfNotNull(reader?.let { OutputConfiguration(it.surface).apply { setPhysicalCameraId(wideId) } })
            val config = SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR, outputs, onHandler, shared.createARSessionStateCallback(state, handler)
            )
            if (size != null && Build.VERSION.SDK_INT >= 29) {
                val ok = try { d.isSessionConfigurationSupported(config) } catch (e: UnsupportedOperationException) { true }
                Log.i("RoomScout", "ultra-wide $size supported: $ok")
                if (!ok) return next()
            }
            engine.wideStatus(size, wideId?.takeIf { size != null }?.let { lens(it) })
            d.createCaptureSession(config)
        } catch (e: Exception) {
            Log.w("RoomScout", "ultra-wide $size: $e")
            if (size != null) next() else fail("capture: ${e.javaClass.simpleName}")
        }
    }

    private val state = object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(s: CameraCaptureSession) {
            capture = s
            try {
                val b = device!!.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
                shared.arCoreSurfaces.forEach(b::addTarget)
                reader?.let { b.addTarget(it.surface) }
                s.setRepeatingRequest(b.build(), results, handler)
            } catch (e: Exception) {
                Log.w("RoomScout", "request: $e")
                if (options.isNotEmpty()) next() else fail("request: ${e.javaClass.simpleName}")
            }
        }

        override fun onActive(s: CameraCaptureSession) {
            if (active || closed) return
            runCatching { session.resume() }.onFailure { return fail("tracking: ${it.javaClass.simpleName}") }
            active = true
            shared.setCaptureCallback(results, handler)
        }

        override fun onConfigureFailed(s: CameraCaptureSession) {
            Log.w("RoomScout", "configuration refused")
            if (options.isNotEmpty()) next() else fail("the phone refused every camera setup")
        }
    }

    private val results = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(s: CameraCaptureSession, r: CaptureRequest, t: TotalCaptureResult) {
            val w = wideId ?: return
            @Suppress("DEPRECATION")
            t.physicalCameraResults[w]?.let { x ->
                engine.wideExposure(x.get(CaptureResult.SENSOR_EXPOSURE_TIME), x.get(CaptureResult.SENSOR_SENSITIVITY),
                    x.get(CaptureResult.LENS_FOCUS_DISTANCE))
            }
        }
    }

    /** Factory measurements of both lenses: view, distortion and where they sit relative to each other. */
    private fun lens(w: String): Map<String, Any?> = mapOf("wide" to describe(w), "main" to describe(mainId()))

    private fun mainId(): String = runCatching {
        val f = manager.getCameraCharacteristics(id).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)!!.min()
        manager.getCameraCharacteristics(id).physicalCameraIds.first {
            manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)!!.min() == f
        }
    }.getOrDefault(id)

    private fun describe(lensId: String): Map<String, Any?> = manager.getCameraCharacteristics(lensId).let {
        val a = it.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val p = it.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val pre = it.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE)
        mapOf(
            "id" to lensId, "focal_mm" to it.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS),
            "sensor_mm" to p?.let { s -> listOf(s.width, s.height) }, "active_array" to a?.let { r -> listOf(r.width(), r.height()) },
            "pre_correction_array" to pre?.let { r -> listOf(r.width(), r.height()) },
            "intrinsic_calibration" to it.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
            "distortion" to it.get(CameraCharacteristics.LENS_DISTORTION),
            "pose_rotation" to it.get(CameraCharacteristics.LENS_POSE_ROTATION),
            "pose_translation" to it.get(CameraCharacteristics.LENS_POSE_TRANSLATION),
            "pose_reference" to it.get(CameraCharacteristics.LENS_POSE_REFERENCE),
            "timestamp_source" to it.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE),
        )
    }

    private fun fail(why: String) {
        Log.e("RoomScout", "dual camera: $why")
        engine.problem(why)
    }

    fun close() {
        closed = true
        runCatching { session.pause() }
        active = false
        runCatching { capture?.close() }
        runCatching { device?.close() }
        engine.dropWide()
        runCatching { reader?.close() }
        thread.quitSafely()
    }
}
