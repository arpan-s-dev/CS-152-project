// Checks for the pure core (no phone needed):  gradle :core:checks
import edu.cs152.roomscout.core.*
import kotlin.math.*
import kotlin.random.Random

private var passed = 0
private fun check(name: String, ok: Boolean) {
    if (!ok) { System.err.println("FAILED: $name"); kotlin.system.exitProcess(1) }
    passed++
}

private fun near(a: Float, b: Float, eps: Float = 1e-4f) = abs(a - b) <= eps
private val LOOK = CamPose(V3(0f, 0f, 0f), 0f, 0f, 0f, 1f)                    // at the origin, looking along -Z

private fun yaw(deg: Float, p: V3 = V3(0f, 0f, 0f)): CamPose {                // + turns right (towards +X)
    val h = Math.toRadians(-deg.toDouble()) / 2
    return CamPose(p, 0f, sin(h).toFloat(), 0f, cos(h).toFloat())
}

/** A straight wall at z = -2 m, from x = -w..w, standing on the floor at y = -1.4. */
private fun wallPoints(w: Float, z: Float = -2f): List<V3> =
    generateSequence(-w) { it + 0.03f }.takeWhile { it <= w }.flatMap { x ->
        (0..9).asSequence().map { k -> V3(x, -1.4f + 0.5f + 0.15f * k, z) } }.toList()

fun main() {
    val rnd = Random(7)
    // geometry
    check("forward is -Z", (LOOK.forward - V3(0f, 0f, -1f)).length() < 1e-5f)
    check("yaw right looks to +X", (yaw(90f).forward - V3(1f, 0f, 0f)).length() < 1e-5f)
    repeat(200) {
        val d = rnd.nextFloat() * 360f - 180f
        check("heading follows yaw", near(turnDeg(headingDeg(LOOK.forward), headingDeg(yaw(d).forward)), turnDeg(0f, d), 0.05f))
        val t = turnDeg(rnd.nextFloat() * 720f, rnd.nextFloat() * 720f)
        check("turn stays in range", t > -180.001f && t <= 180.001f)
    }
    check("angle between poses", near(angleBetweenDeg(LOOK, yaw(30f)), 30f, 0.05f))
    // depth: the image centre lands straight ahead, a pixel to the right lands to the right
    val k = Intrinsics(1000f, 1000f, 960f, 540f, 1920, 1080)
    check("centre pixel", (backproject(k, LOOK, 960f, 540f, 2f) - V3(0f, 0f, -2f)).length() < 1e-5f)
    val r = backproject(k, LOOK, 1460f, 40f, 2f)
    check("right and up", near(r.x, 1f) && near(r.y, 1f) && near(r.z, -2f))
    val small = k.scaledTo(160, 90)
    check("the small depth map sees the same point",
        (backproject(small, LOOK, 1460f / 12, 40f / 12, 2f) - r).length() < 1e-3f)
    check("blur prediction", near(blurPixels(0.5f, 0.01f, 1500f), 7.5f))
    // grid
    repeat(500) {
        val v = rnd.nextFloat() * 20f - 10f
        val i = indexOf(cellOf(v), cellOf(0f))
        check("cell centre is within half a cell", abs(centre(i).x - v) <= CELL / 2 + 1e-3f)
        check("sector in range", sectorOf(rnd.nextFloat() - 0.5f, rnd.nextFloat() - 0.5f) in 0 until SECTORS)
    }
    // coverage grows with more views from more directions, and old maps never change
    val empty = RoomMap()
    val one = empty.withKeyframe(V3(0f, 0f, 0f), wallPoints(1.5f))
    check("the old map is untouched", empty.coverage().walls == 0 && empty.keyframes == 0)
    check("a wall appears", one.coverage().walls in 25..40)
    check("one view is weak", one.coverage().good == 0 && one.coverage().weak == one.coverage().walls)
    val same = (1..5).fold(empty) { m, _ -> m.withKeyframe(V3(0f, 0f, 0f), wallPoints(0.4f)) }
    check("many views from one side are not good", same.coverage().good < same.coverage().walls)
    val around = listOf(-3f, -1f, 0f, 1f, 3f).fold(empty) { m, x -> m.withKeyframe(V3(x, 0f, 0f), wallPoints(0.4f)) }
    check("different directions make it good", around.coverage().percent > 80)
    val far = (1..6).fold(empty) { m, i -> m.withKeyframe(V3(i.toFloat(), 0f, 9f), wallPoints(0.4f)) }
    check("far views do not count", far.coverage().good == 0)
    val floorOnly = empty.withKeyframe(V3(0f, 0f, 0f), List(50) { V3(0.5f, -1.4f, -1f) })
    check("the floor is not a wall", floorOnly.coverage().walls == 0 && floorOnly.floor.sum() == 50)
    // views: a wall in front counts, one behind you or hidden behind another wall does not
    val both = empty.withPoints(wallPoints(1.0f, -2f) + wallPoints(1.0f, 2f) + wallPoints(1.0f, -3f))
    check("points alone are not a view", both.coverage().weak == both.coverage().walls && both.keyframes == 0)
    val viewed = (1..5).fold(both) { m, k -> m.withView(V3(if (k % 2 == 0) -0.8f else 0.8f, 0f, 0f), V3(0f, 0f, -1f)) }
    val at = { z: Float -> indexOf(cellOf(0f), cellOf(z)) }
    check("the wall ahead was viewed", viewed.views[at(-2f)] == 5)
    check("the wall behind was not", viewed.views[at(2f)] == 0)
    check("a hidden wall was not", viewed.views[at(-3f)] == 0)
    check("too narrow a view misses the side", both.withView(V3(0f, 0f, 0f), V3(1f, 0f, 0f)).views[at(-2f)] == 0)
    // clusters
    val cells = setOf(indexOf(10, 10), indexOf(11, 11), indexOf(50, 50))
    check("touching cells group", clusters(cells).map { it.size }.sorted() == listOf(1, 2))
    // guidance
    val walk = (0..60).fold(one) { m, i -> m.withPosition(V3(i * 0.1f, 0f, 0f)) }
    val ok = Now(true, LOOK, 0.5f, 10f, 400)
    check("lost comes first", advise(walk, ok.copy(tracking = false)).kind == Kind.LOST)
    check("too fast", advise(walk, ok.copy(blurPx = 9f)).kind == Kind.SLOW)
    check("too dark", advise(walk, ok.copy(exposureMs = 40f, iso = 6400)).kind == Kind.DARK)
    check("start by scouting", advise(empty, ok).kind == Kind.SCOUT)
    check("a message from the PC is shown", advise(walk, ok.copy(message = "Film the door")).text == "Film the door")
    val longWall = empty.withKeyframe(V3(0f, 0f, 0f), wallPoints(2.5f)).let { m -> (0..60).fold(m) { a, i -> a.withPosition(V3(i * 0.1f, 0f, 0f)) } }
    val fill = advise(longWall, ok.copy(pose = yaw(0f, V3(0f, 0f, 0f))))
    check("weak wall ahead is suggested", fill.kind == Kind.FILL && abs(fill.turn!!) < 20f && near(fill.metres!!, 2f, 0.4f))
    val behind = advise(longWall, ok.copy(pose = yaw(180f, V3(0f, 0f, 0f))))
    check("the same wall behind you says so", behind.text.contains("behind you"))
    val right = advise(longWall, ok.copy(pose = yaw(-60f, V3(0f, 0f, 0f))))
    check("turn direction is right", right.turn!! > 30f && right.text.contains("right"))
    val goodWall = listOf(-3f, -1f, 0f, 1f, 3f).fold(empty) { m, x -> m.withKeyframe(V3(x, 0f, 0f), wallPoints(2.4f)) }
    val goodLoop = ((0..80).map { it * 0.1f } + (80 downTo 0).map { it * 0.1f }).fold(goodWall) { m, x -> m.withPosition(V3(x, 0f, 0f)) }
    val end = advise(goodLoop, ok)
    check("a finished loop says done (or only specks are weak)", end.kind == Kind.DONE || end.kind == Kind.FILL)
    val open = (0..120).fold(around.withKeyframe(V3(0f, 0f, 0f), emptyList())) { m, i -> m.withPosition(V3(i * 0.1f, 0f, 0f)) }
    check("an open walk asks to come back", advise(open.copy(), ok).let { it.kind == Kind.CLOSE || it.kind == Kind.SCOUT || it.kind == Kind.FILL })
    check("loop closing", loopClosed(goodLoop) && !loopClosed(open))
    // keyframes
    val a = Candidate(0, 0.2f, 100f, LOOK)
    check("steadier wins", better(a.copy(blurPx = 5f), a) && !better(a, a.copy(blurPx = 5f)))
    check("sharper wins", better(a, a.copy(sharp = 200f)))
    check("standing still is skipped", !movedEnough(LOOK, LOOK) && movedEnough(LOOK, yaw(5f)) && movedEnough(null, LOOK))
    check("windows", windowOver(0, WINDOW_NS) && !windowOver(0, WINDOW_NS - 1))
    val crisp = ByteArray(64 * 64) { if ((it / 4) % 2 == 0) 0 else -1 }
    val flat = ByteArray(64 * 64) { 100 }
    check("sharpness", sharpness(crisp, 64, 64) > 100f && sharpness(flat, 64, 64) < 1e-3f)
    // json, names, secrets
    check("json", json(mapOf("a" to listOf(1, 2.5f, "x\"y\n"), "b" to null, "c" to true)) == "{\"a\":[1,2.5,\"x\\\"y\\n\"],\"b\":null,\"c\":true}")
    check("no NaN in json", json(Float.NaN) == "null")
    check("safe names", safeName("f00012.jpg") && !safeName("../x") && !safeName("a/b") && !safeName("a..b") && !safeName(""))
    check("secrets", sameSecret("123456", "123456") && !sameSecret("123456", "123457") && !sameSecret("1", "12"))
    println("core checks passed: $passed")
}
