package edu.cs152.roomscout

import android.opengl.GLES11Ext
import android.opengl.GLES30
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Draws ARCore's camera picture behind everything else (OpenGL needs this little object with state). */
class Background {
    var texture = 0
        private set
    private var program = 0
    private var ready = false
    private val ndc = floats(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    private val uv = floats(FloatArray(8))

    fun create() {
        ready = false
        texture = IntArray(1).also { GLES30.glGenTextures(1, it, 0) }[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        for (p in intArrayOf(GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_TEXTURE_WRAP_T))
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, p, GLES30.GL_CLAMP_TO_EDGE)
        for (p in intArrayOf(GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_TEXTURE_MAG_FILTER))
            GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, p, GLES30.GL_LINEAR)
        program = GLES30.glCreateProgram().also { p ->
            GLES30.glAttachShader(p, shader(GLES30.GL_VERTEX_SHADER, VERT))
            GLES30.glAttachShader(p, shader(GLES30.GL_FRAGMENT_SHADER, FRAG))
            GLES30.glLinkProgram(p)
        }
    }

    fun draw(frame: Frame) {
        if (frame.timestamp == 0L) return                   // no camera picture yet
        if (!ready || frame.hasDisplayGeometryChanged()) {
            ndc.rewind()
            uv.rewind()
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, ndc, Coordinates2d.TEXTURE_NORMALIZED, uv
            )
            ready = true
        }
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(program)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        val a = GLES30.glGetAttribLocation(program, "pos")
        val b = GLES30.glGetAttribLocation(program, "uv")
        ndc.rewind()
        uv.rewind()
        GLES30.glEnableVertexAttribArray(a)
        GLES30.glEnableVertexAttribArray(b)
        GLES30.glVertexAttribPointer(a, 2, GLES30.GL_FLOAT, false, 0, ndc)
        GLES30.glVertexAttribPointer(b, 2, GLES30.GL_FLOAT, false, 0, uv)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(a)
        GLES30.glDisableVertexAttribArray(b)
    }

    private fun shader(type: Int, src: String): Int = GLES30.glCreateShader(type).also {
        GLES30.glShaderSource(it, src)
        GLES30.glCompileShader(it)
    }

    private fun floats(v: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(v.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(v); rewind() }

    private companion object {
        const val VERT = "attribute vec2 pos; attribute vec2 uv; varying vec2 v;\n" +
            "void main(){ v = uv; gl_Position = vec4(pos, 0.0, 1.0); }"
        const val FRAG = "#extension GL_OES_EGL_image_external : require\nprecision mediump float;\n" +
            "varying vec2 v; uniform samplerExternalOES t;\nvoid main(){ gl_FragColor = texture2D(t, v); }"
    }
}
