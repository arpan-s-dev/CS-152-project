package edu.cs152.roomscout

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A copy of one camera picture (NV21), taken quickly so ARCore's buffer can be released at once. */
class Picture(val width: Int, val height: Int, val nv21: ByteArray) {
    private fun yuv() = YuvImage(nv21, ImageFormat.NV21, width, height, null)

    fun saveJpeg(file: File, quality: Int = 95) =
        file.outputStream().use { yuv().compressToJpeg(Rect(0, 0, width, height), quality, it) }

    fun jpeg(quality: Int): ByteArray =
        ByteArrayOutputStream().also { yuv().compressToJpeg(Rect(0, 0, width, height), quality, it) }.toByteArray()
}

/** A small grey copy (every n-th pixel), only used to measure sharpness. */
fun smallGrey(img: Image, step: Int): Triple<ByteArray, Int, Int> {
    val plane = img.planes[0]
    val w = img.width / step
    val h = img.height / step
    val out = ByteArray(w * h)
    val row = ByteArray(plane.rowStride)
    val buf = plane.buffer.duplicate()
    for (r in 0 until h) {
        buf.position(r * step * plane.rowStride)
        buf.get(row, 0, minOf(row.size, buf.remaining()))
        for (c in 0 until w) out[r * w + c] = row[c * step]
    }
    return Triple(out, w, h)
}

/** YUV_420_888 -> NV21, whatever the strides are, keeping every `step`-th pixel (1 = full size). */
fun toNv21(img: Image, step: Int, into: ByteArray?): Picture {
    val w = img.width / step / 2 * 2
    val h = img.height / step / 2 * 2
    val size = w * h * 3 / 2
    val out = if (into != null && into.size == size) into else ByteArray(size)
    val yp = img.planes[0]
    val up = img.planes[1]
    val vp = img.planes[2]
    val yb = yp.buffer.duplicate()
    if (step == 1) for (r in 0 until h) {
        yb.position(r * yp.rowStride)
        yb.get(out, r * w, w)
    } else {
        val row = ByteArray(yp.rowStride)
        for (r in 0 until h) {
            yb.position(r * step * yp.rowStride)
            yb.get(row, 0, minOf(row.size, yb.remaining()))
            for (c in 0 until w) out[r * w + c] = row[c * step]
        }
    }
    val ub = up.buffer.duplicate()
    val vb = vp.buffer.duplicate()
    val ur = ByteArray(up.rowStride)
    val vr = ByteArray(vp.rowStride)
    var o = w * h
    for (r in 0 until h / 2) {
        ub.position(r * step * up.rowStride)
        ub.get(ur, 0, minOf(ur.size, ub.remaining()))
        vb.position(r * step * vp.rowStride)
        vb.get(vr, 0, minOf(vr.size, vb.remaining()))
        for (c in 0 until w / 2) {
            out[o++] = vr[c * step * vp.pixelStride]
            out[o++] = ur[c * step * up.pixelStride]
        }
    }
    return Picture(w, h, out)
}

/** Raw depth: millimetres (16 bit) and a confidence (0..255) per pixel. */
class Depth(val width: Int, val height: Int, val mm: ShortArray, val conf: ByteArray, val timeNs: Long) {
    fun metres(i: Int): Float = (mm[i].toInt() and 0xFFFF) / 1000f
    fun confidence(i: Int): Int = conf[i].toInt() and 255

    /** Little-endian: width, height (int32), depth (uint16 x N), confidence (uint8 x N). */
    fun save(file: File) {
        val b = ByteBuffer.allocate(8 + mm.size * 2 + conf.size).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(width).putInt(height)
        mm.forEach { b.putShort(it) }
        b.put(conf)
        file.writeBytes(b.array())
    }
}

fun readDepth(depth: Image, conf: Image): Depth {
    val w = depth.width
    val h = depth.height
    val dp = depth.planes[0]
    val cp = conf.planes[0]
    val db = dp.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
    val cb = cp.buffer.duplicate()
    val mm = ShortArray(w * h)
    val cf = ByteArray(w * h)
    for (r in 0 until h) for (c in 0 until w) {
        mm[r * w + c] = db.getShort(r * dp.rowStride + c * dp.pixelStride)
        cf[r * w + c] = cb.get(r * cp.rowStride + c * cp.pixelStride)
    }
    return Depth(w, h, mm, cf, depth.timestamp)
}
