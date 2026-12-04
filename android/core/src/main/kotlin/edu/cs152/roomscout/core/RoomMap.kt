// The live room map: a top-down grid that remembers what was seen, from which directions and how close.
// Every update returns a NEW map (arrays are copied once per update batch, never changed in place).
package edu.cs152.roomscout.core

import kotlin.math.*

const val CELL = 0.10f                 // metres per grid cell
const val SIZE = 240                   // 24 m x 24 m around the starting point
const val SECTORS = 8                  // viewing directions, 45 degrees each
const val WALL_LOW = 0.35f             // points this far above the floor (and below WALL_HIGH) are walls or furniture
const val WALL_HIGH = 2.30f
const val WALL_POINTS = 6              // a few stray points do not make a wall
const val NEAR = 4.0f                  // only views from within 4 m count as coverage
const val GOOD_VIEWS = 4               // a wall cell is well covered with this many views...
const val GOOD_SECTORS = 2             // ...from at least this many different directions

class RoomMap(
    val wall: IntArray = IntArray(SIZE * SIZE),        // points that landed here at wall height
    val floor: IntArray = IntArray(SIZE * SIZE),       // points that landed here at floor height
    val views: IntArray = IntArray(SIZE * SIZE),       // keyframes that saw this wall cell from nearby
    val sectors: IntArray = IntArray(SIZE * SIZE),     // one bit per direction it was seen from
    val path: List<V3> = emptyList(),
    val floorY: Float = -1.4f,
    val keyframes: Int = 0,
) {
    fun copy(
        wall: IntArray = this.wall, floor: IntArray = this.floor, views: IntArray = this.views,
        sectors: IntArray = this.sectors, path: List<V3> = this.path, floorY: Float = this.floorY,
        keyframes: Int = this.keyframes,
    ) = RoomMap(wall, floor, views, sectors, path, floorY, keyframes)
}

fun cellOf(v: Float): Int = floor(v / CELL).toInt() + SIZE / 2
fun inside(cx: Int, cz: Int) = cx in 0 until SIZE && cz in 0 until SIZE
fun indexOf(cx: Int, cz: Int) = cz * SIZE + cx
fun centre(index: Int) =
    V3(((index % SIZE) - SIZE / 2 + 0.5f) * CELL, 0f, ((index / SIZE) - SIZE / 2 + 0.5f) * CELL)

/** Which 45-degree sector a direction on the floor falls in. */
fun sectorOf(dx: Float, dz: Float): Int =
    floor((atan2(dz.toDouble(), dx.toDouble()) + PI) / (2 * PI) * SECTORS).toInt().mod(SECTORS)

fun RoomMap.isWall(i: Int) = wall[i] >= WALL_POINTS

enum class Cover { UNKNOWN, WEAK, FAIR, GOOD }

fun RoomMap.cover(i: Int): Cover = when {
    !isWall(i) -> Cover.UNKNOWN
    views[i] >= GOOD_VIEWS && Integer.bitCount(sectors[i]) >= GOOD_SECTORS -> Cover.GOOD
    views[i] >= 2 -> Cover.FAIR
    else -> Cover.WEAK
}

/** Add one keyframe: the points it measured and where the camera stood. */
fun RoomMap.withKeyframe(camera: V3, points: List<V3>): RoomMap {
    val w = wall.copyOf()
    val f = floor.copyOf()
    val vw = views.copyOf()
    val s = sectors.copyOf()
    val seen = HashSet<Int>()
    for (p in points) {
        val cx = cellOf(p.x)
        val cz = cellOf(p.z)
        if (!inside(cx, cz)) continue
        val i = indexOf(cx, cz)
        val h = p.y - floorY
        if (h in WALL_LOW..WALL_HIGH) {
            w[i]++
            if (hypot(p.x - camera.x, p.z - camera.z) <= NEAR) seen += i
        } else if (abs(h) < 0.15f) f[i]++
    }
    for (i in seen) {
        val c = centre(i)
        vw[i]++
        s[i] = s[i] or (1 shl sectorOf(camera.x - c.x, camera.z - c.z))
    }
    return copy(wall = w, floor = f, views = vw, sectors = s, keyframes = keyframes + 1)
}

/** Add measured points only (walls, furniture, floor), without counting a view. */
fun RoomMap.withPoints(points: List<V3>): RoomMap {
    if (points.isEmpty()) return this
    val w = wall.copyOf()
    val f = floor.copyOf()
    for (p in points) {
        val cx = cellOf(p.x)
        val cz = cellOf(p.z)
        if (!inside(cx, cz)) continue
        val h = p.y - floorY
        if (h in WALL_LOW..WALL_HIGH) w[indexOf(cx, cz)]++ else if (abs(h) < 0.15f) f[indexOf(cx, cz)]++
    }
    return copy(wall = w, floor = f)
}

/** Nothing solid between two places (the last 20 cm may be the wall itself). */
fun RoomMap.clear(from: V3, to: V3): Boolean {
    val d = hypot(to.x - from.x, to.z - from.z)
    val steps = floor((d - 0.20f) / (CELL * 0.5f)).toInt()
    return (1..maxOf(0, steps)).none { k ->
        val u = k * CELL * 0.5f / d
        val cx = cellOf(from.x + (to.x - from.x) * u)
        val cz = cellOf(from.z + (to.z - from.z) * u)
        inside(cx, cz) && isWall(indexOf(cx, cz))
    }
}

/** Count one saved picture: every known wall within reach, inside the view and not hidden behind another wall. */
fun RoomMap.withView(camera: V3, forward: V3, halfAngleDeg: Float = 32f): RoomMap {
    val vw = views.copyOf()
    val s = sectors.copyOf()
    val reach = (NEAR / CELL).toInt()
    val cx0 = cellOf(camera.x)
    val cz0 = cellOf(camera.z)
    val look = headingDeg(forward)
    for (cz in cz0 - reach..cz0 + reach) for (cx in cx0 - reach..cx0 + reach) {
        if (!inside(cx, cz)) continue
        val i = indexOf(cx, cz)
        if (!isWall(i)) continue
        val c = centre(i)
        val dx = c.x - camera.x
        val dz = c.z - camera.z
        val d = hypot(dx, dz)
        if (d < 0.3f || d > NEAR || abs(turnDeg(look, headingDeg(V3(dx, 0f, dz)))) > halfAngleDeg || !clear(camera, c)) continue
        vw[i]++
        s[i] = s[i] or (1 shl sectorOf(-dx, -dz))
    }
    return copy(views = vw, sectors = s, keyframes = keyframes + 1)
}

/** Remember the walk (one point every 10 cm). */
fun RoomMap.withPosition(p: V3): RoomMap =
    if (path.isNotEmpty() && (path.last() - p).length() < 0.10f) this else copy(path = path + p)

fun RoomMap.walked(): Float = path.zipWithNext { a, b -> (b - a).length() }.sum()

data class Coverage(val walls: Int, val good: Int, val weak: Int) {
    val percent: Int get() = if (walls == 0) 0 else (100f * good / walls).roundToInt()
}

fun RoomMap.coverage(): Coverage {
    val c = wall.indices.filter { isWall(it) }.map { cover(it) }
    return Coverage(c.size, c.count { it == Cover.GOOD }, c.count { it == Cover.WEAK })
}

/** Groups of touching cells (8 neighbours); used to find weak stretches of wall. */
fun clusters(cells: Set<Int>): List<Set<Int>> {
    tailrec fun grow(frontier: List<Int>, got: Set<Int>): Set<Int> {
        if (frontier.isEmpty()) return got
        val next = frontier.flatMap { i ->
            val x = i % SIZE
            val z = i / SIZE
            (-1..1).flatMap { dz -> (-1..1).map { dx -> Pair(x + dx, z + dz) } }
                .filter { (a, b) -> inside(a, b) }.map { (a, b) -> indexOf(a, b) }
        }.filter { it in cells && it !in got }.distinct()
        return grow(next, got + next)
    }

    tailrec fun go(left: Set<Int>, acc: List<Set<Int>>): List<Set<Int>> {
        val start = left.firstOrNull() ?: return acc
        val c = grow(listOf(start), setOf(start))
        return go(left - c, acc + listOf(c))
    }
    return go(cells, emptyList())
}
