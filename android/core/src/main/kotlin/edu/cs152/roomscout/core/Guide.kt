// What to tell the person holding the phone. One pure function from what we know to one piece of advice.
package edu.cs152.roomscout.core

import kotlin.math.*

enum class Kind { LOST, SLOW, DARK, MESSAGE, SCOUT, FILL, CLOSE, DONE }

data class Advice(
    val kind: Kind, val text: String, val target: V3? = null, val turn: Float? = null, val metres: Float? = null,
)

/** Everything the guide looks at. blurPx = predicted motion blur of the current view. */
data class Now(
    val tracking: Boolean, val pose: CamPose?, val blurPx: Float, val exposureMs: Float, val iso: Int,
    val message: String? = null, val messageTarget: V3? = null,
)

const val MAX_BLUR_PX = 6.0f            // smoothed over half a second; a first real walk showed 3 px flags normal walking
const val MIN_CLUSTER = 5              // ignore specks: a weak stretch is at least half a metre of wall
const val STAND_OFF = 1.8f             // film a weak stretch from about this far away

private fun one(x: Float): String = String.format(java.util.Locale.US, "%.1f", x)

fun sayTurn(t: Float): String = when {
    abs(t) < 15f -> "straight ahead"
    abs(t) > 150f -> "behind you"
    else -> "${abs(t).roundToInt()}° to the ${if (t > 0) "right" else "left"}"
}

/** Towards a point: which way to turn (degrees, + is right) and how far it is. */
fun toward(pose: CamPose, to: V3): Pair<Float, Float> {
    val d = V3(to.x - pose.p.x, 0f, to.z - pose.p.z)
    return Pair(turnDeg(headingDeg(pose.forward), headingDeg(d)), d.length())
}

/** A real cell of the stretch closest to its average, so the target is never in empty space. */
fun middle(c: Set<Int>): V3 {
    val m = c.fold(V3(0f, 0f, 0f)) { a, i -> a + centre(i) } * (1f / c.size)
    return c.map(::centre).minByOrNull { (it - m).length() }!!
}

/** The weak stretch of wall worth filming next: near, long, and not needing a full turn. */
fun weakestStretch(map: RoomMap, pose: CamPose): V3? {
    val weak = map.wall.indices.filter { map.isWall(it) && map.cover(it) != Cover.GOOD }.toSet()
    return clusters(weak).filter { it.size >= MIN_CLUSTER }.map { Pair(middle(it), it.size) }.minByOrNull { (p, n) ->
        val (turn, dist) = toward(pose, p)
        dist + abs(turn) / 90f - min(n, 40) / 20f
    }?.first
}

/** A walk that came back to where it started lets its two ends be matched, which removes drift. */
fun loopClosed(map: RoomMap): Boolean {
    val a = map.path.firstOrNull() ?: return false
    val b = map.path.last()
    return map.walked() > 10f && hypot(b.x - a.x, b.z - a.z) < 1.0f
}

fun advise(map: RoomMap, now: Now): Advice {
    val pose = now.pose
    if (!now.tracking || pose == null)
        return Advice(Kind.LOST, "Lost track. Point back at something you already filmed and move slowly.")
    if (now.blurPx > MAX_BLUR_PX) return Advice(Kind.SLOW, "Turn more slowly, the picture is smearing.")
    if (now.exposureMs > 33f && now.iso > 3000)
        return Advice(Kind.DARK, "Too dark here. Switch on a light or move on.")
    if (now.message != null) {
        val t = now.messageTarget ?: return Advice(Kind.MESSAGE, now.message)
        val (turn, dist) = toward(pose, t)
        return Advice(Kind.MESSAGE, now.message, t, turn, dist)
    }
    if (map.walked() < 4f || map.coverage().walls < 40)
        return Advice(Kind.SCOUT, "Walk slowly along the walls, phone upright, 1-2 m away from them.")
    weakestStretch(map, pose)?.let { spot ->
        val (turn, dist) = toward(pose, spot)
        val text = if (dist > STAND_OFF + 0.5f) "Weak spot ${sayTurn(turn)}, ${one(dist)} m away. Walk closer and film it."
        else "Weak spot ${sayTurn(turn)}. Film it while stepping sideways."
        return Advice(Kind.FILL, text, spot, turn, dist)
    }
    if (!loopClosed(map)) {
        val start = map.path.first()
        val (turn, dist) = toward(pose, start)
        return Advice(Kind.CLOSE, "Walls look good. Finish where you started: ${sayTurn(turn)}, ${one(dist)} m.", start, turn, dist)
    }
    return Advice(Kind.DONE, "Done: ${map.coverage().percent}% of the walls are well covered. You can stop.")
}
