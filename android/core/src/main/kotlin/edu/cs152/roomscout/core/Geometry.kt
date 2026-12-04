// Small vector maths for the capture app. Pure: no Android, no ARCore, no mutation.
// World frame = ARCore's: metres, +Y up (gravity), so the floor is the x-z plane.
package edu.cs152.roomscout.core

import kotlin.math.*

data class V3(val x: Float, val y: Float, val z: Float) {
    operator fun plus(o: V3) = V3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: V3) = V3(x - o.x, y - o.y, z - o.z)
    operator fun times(k: Float) = V3(x * k, y * k, z * k)
    fun dot(o: V3) = x * o.x + y * o.y + z * o.z
    fun length() = sqrt(dot(this))
}

/** Where the camera was: position and unit quaternion (x, y, z, w). Camera axes are OpenGL: it looks down -Z. */
data class CamPose(val p: V3, val qx: Float, val qy: Float, val qz: Float, val qw: Float) {
    fun rotate(v: V3): V3 {
        val u = V3(qx, qy, qz)
        val t = cross(u, v) * 2f
        return v + t * qw + cross(u, t)
    }

    val forward: V3 get() = rotate(V3(0f, 0f, -1f))
}

fun cross(a: V3, b: V3) = V3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)

/** Compass-style heading on the floor, degrees: 0 looks along -Z, 90 looks along +X. */
fun headingDeg(v: V3): Float = Math.toDegrees(atan2(v.x.toDouble(), (-v.z).toDouble())).toFloat()

/** Signed difference in (-180, 180]: positive means turn right. */
fun turnDeg(fromDeg: Float, toDeg: Float): Float {
    val d = (toDeg - fromDeg).mod(360f)
    return if (d > 180f) d - 360f else d
}

/** Angle between two camera poses, degrees. */
fun angleBetweenDeg(a: CamPose, b: CamPose): Float {
    val d = abs(a.qx * b.qx + a.qy * b.qy + a.qz * b.qz + a.qw * b.qw).coerceIn(0f, 1f)
    return Math.toDegrees(2.0 * acos(d.toDouble())).toFloat()
}

data class Intrinsics(val fx: Float, val fy: Float, val cx: Float, val cy: Float, val width: Int, val height: Int) {
    /** The same lens for a differently sized image of the same scene (e.g. the small depth map). */
    fun scaledTo(w: Int, h: Int) =
        Intrinsics(fx * w / width, fy * h / height, cx * w / width, cy * h / height, w, h)
}

/** Depth pixel (u, v, metres) -> world point. ARCore depth is along the viewing axis; image v grows downwards. */
fun backproject(k: Intrinsics, pose: CamPose, u: Float, v: Float, depth: Float): V3 =
    pose.p + pose.rotate(V3((u - k.cx) / k.fx * depth, -(v - k.cy) / k.fy * depth, -depth))

/** Predicted motion blur in pixels while the shutter was open: turning speed x exposure x focal length. */
fun blurPixels(turnRadPerSec: Float, exposureSec: Float, focalPx: Float): Float =
    turnRadPerSec * exposureSec * focalPx
