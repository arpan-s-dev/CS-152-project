package edu.cs152.roomscout

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.widget.FrameLayout
import android.widget.Toast
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Session
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.UnavailableException
import edu.cs152.roomscout.core.Kind
import edu.cs152.roomscout.core.coverage
import edu.cs152.roomscout.core.walked
import java.io.File
import java.security.SecureRandom
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** The one screen: camera picture, room map, advice and a record button. */
class CaptureActivity : Activity(), GLSurfaceView.Renderer {
    private lateinit var view: GLSurfaceView
    private lateinit var engine: Engine
    private lateinit var hud: Hud
    private lateinit var link: Link
    private lateinit var code: String
    private val background = Background()
    private val main = Handler(Looper.getMainLooper())

    @Volatile private var session: Session? = null
    @Volatile private var dual: DualCamera? = null
    private var askedInstall = false
    private var viewport = Pair(1, 1)
    private var viewportChanged = true
    private var lastKind: Kind? = null

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        // The PC starts the app with a pairing code. It is remembered, so opening the app by hand keeps the link.
        val saved6 = getPreferences(MODE_PRIVATE)
        val sent = intent.getStringExtra("code")?.takeIf { it.matches(Regex("[0-9]{6}")) }
        code = sent ?: saved6.getString("code", null) ?: "%06d".format(SecureRandom().nextInt(1_000_000))
        saved6.edit().putString("code", code).apply()
        engine = Engine(applicationContext, File(getExternalFilesDir(null), "sessions").apply { mkdirs() })
        hud = Hud(this) { toggle() }
        view = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(this@CaptureActivity)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        setContentView(FrameLayout(this).apply { addView(view); addView(hud.root) })
        link = Link(engine, code) { on -> main.post { if (on != (engine.recording != null)) toggle() } }.also { it.start() }
        main.post(::refresh)
    }

    override fun onNewIntent(i: Intent) {
        super.onNewIntent(i)
        val next = i.getStringExtra("code") ?: return
        if (next != code && engine.recording == null) { setIntent(i); recreate() }
    }

    private fun toggle() {
        if (engine.recording == null) {
            if (engine.pose == null) return toast("Move the phone slowly until it finds its position.")
            engine.start()
        } else engine.stop()
    }

    private fun refresh() {
        val rec = engine.recording
        val a = engine.advice
        val cov = engine.map.coverage()
        hud.update(HudState(
            recording = rec != null, seconds = rec?.let { ((System.currentTimeMillis() - it.startedMs) / 1000).toInt() } ?: 0,
            keyframes = engine.keyframes, coveragePercent = cov.percent, walls = cov.walls, walkedM = engine.map.walked(),
            blurPx = engine.blurPx, linked = link.linked(),
            linkText = (if (link.linked()) "linked to the PC" else "not linked, code $code") +
                (engine.trouble?.let { ", problem: $it" } ?: if (engine.wideOn()) ", both lenses on" else ", main lens only"),
            advice = a, map = engine.map, pose = engine.pose, warm = engine.warm(),
        ))
        if (a != null && a.kind != lastKind) {
            if (rec != null && (a.kind == Kind.LOST || a.kind == Kind.SLOW)) buzz()
            lastKind = a.kind
        }
        main.postDelayed(::refresh, 200)
    }

    private fun buzz() = (getSystemService(VIBRATOR_SERVICE) as Vibrator)
        .vibrate(VibrationEffect.createOneShot(60, VibrationEffect.DEFAULT_AMPLITUDE))

    // ---- ARCore lifecycle -------------------------------------------------------------------------------------------
    override fun onResume() {
        super.onResume()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
            return requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
        try {
            if (session == null) {
                if (ArCoreApk.getInstance().requestInstall(this, !askedInstall) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    askedInstall = true
                    return
                }
                session = Session(this, java.util.EnumSet.of(Session.Feature.SHARED_CAMERA)).also { engine.configure(it) }
            }
            dual = DualCamera(applicationContext, session!!, engine)      // opens on the first drawn frame
        } catch (e: UnavailableException) {
            session = null
            return toast("Google Play Services for AR is not available: ${e.javaClass.simpleName}")
        } catch (e: CameraNotAvailableException) {
            session = null
            return toast("The camera is in use by another app. Close it and try again.")
        }
        engine.resume()
        view.onResume()
    }

    override fun onPause() {
        super.onPause()
        engine.pause()
        view.onPause()
        dual?.close()
        dual = null
    }

    override fun onDestroy() {
        engine.stop()
        link.stop()
        main.removeCallbacksAndMessages(null)
        session?.close()
        session = null
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (results.firstOrNull() != PackageManager.PERMISSION_GRANTED) toast("Room Scout needs the camera to work.")
    }

    // ---- drawing (GL thread) ------------------------------------------------------------------------------------------
    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0f, 0f, 0f, 1f)
        background.create()
    }

    override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) {
        GLES30.glViewport(0, 0, w, h)
        viewport = Pair(w, h)
        viewportChanged = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        val d = dual ?: return
        d.open(background.texture)
        if (!d.active) return
        if (viewportChanged) {
            @Suppress("DEPRECATION")
            s.setDisplayGeometry(windowManager.defaultDisplay.rotation, viewport.first, viewport.second)
            viewportChanged = false
        }
        val frame = runCatching { s.update() }.getOrNull() ?: return
        background.draw(frame)
        runCatching { engine.onFrame(s, frame) }.onFailure { android.util.Log.e("RoomScout", "frame", it) }
    }

    private fun toast(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()
}
