// Which camera frames to keep: the steadiest, sharpest one in each short window, and only if the phone moved.
package edu.cs152.roomscout.core

data class Candidate(val timeNs: Long, val blurPx: Float, val sharp: Float, val pose: CamPose)

const val WINDOW_NS = 200_000_000L      // at most one keyframe per 0.2 s (5 per second, like the video pipeline)
const val MIN_MOVE = 0.04f              // metres
const val MIN_TURN = 2.5f               // degrees

/** Higher is better: sharp, and little predicted smear. */
fun score(c: Candidate): Float = c.sharp / (1f + c.blurPx)

fun better(a: Candidate?, b: Candidate): Boolean = a == null || score(b) > score(a)

fun windowOver(startNs: Long, nowNs: Long): Boolean = nowNs - startNs >= WINDOW_NS

/** Standing still would save the same picture again and again. */
fun movedEnough(last: CamPose?, now: CamPose): Boolean =
    last == null || (now.p - last.p).length() >= MIN_MOVE || angleBetweenDeg(last, now) >= MIN_TURN

/** Variance of a Laplacian on a small grey picture: blurry pictures have few edges, so a low value. */
fun sharpness(y: ByteArray, w: Int, h: Int): Float {
    if (w < 3 || h < 3) return 0f
    var sum = 0.0
    var sq = 0.0
    var n = 0
    for (r in 1 until h - 1) for (c in 1 until w - 1) {
        val i = r * w + c
        val v = 4 * (y[i].toInt() and 255) - (y[i - 1].toInt() and 255) - (y[i + 1].toInt() and 255) -
            (y[i - w].toInt() and 255) - (y[i + w].toInt() and 255)
        sum += v
        sq += v.toDouble() * v
        n++
    }
    val m = sum / n
    return (sq / n - m * m).toFloat()
}
