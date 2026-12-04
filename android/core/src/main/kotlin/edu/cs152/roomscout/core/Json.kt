// A tiny JSON writer, so the pure core needs no library (and runs on the PC in its checks).
package edu.cs152.roomscout.core

fun json(v: Any?): String = when (v) {
    null -> "null"
    is String -> quote(v)
    is Float -> if (v.isFinite()) v.toString() else "null"
    is Double -> if (v.isFinite()) v.toString() else "null"
    is Number, is Boolean -> v.toString()
    is FloatArray -> json(v.toList())
    is Iterable<*> -> v.joinToString(",", "[", "]") { json(it) }
    is Map<*, *> -> v.entries.joinToString(",", "{", "}") { quote(it.key.toString()) + ":" + json(it.value) }
    is V3 -> json(listOf(v.x, v.y, v.z))
    else -> quote(v.toString())
}

fun quote(s: String): String = buildString {
    append('"')
    for (c in s) when {
        c == '"' -> append("\\\"")
        c == '\\' -> append("\\\\")
        c == '\n' -> append("\\n")
        c < ' ' -> append(String.format("\\u%04x", c.code))
        else -> append(c)
    }
    append('"')
}

private val SAFE = Regex("[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")

/** Names the phone serves must be plain file names: no folders, no "..". */
fun safeName(s: String): Boolean = SAFE.matches(s) && ".." !in s

/** Compare secrets without leaking how many characters matched. */
fun sameSecret(a: String, b: String): Boolean {
    if (a.length != b.length) return false
    return a.indices.fold(0) { acc, i -> acc or (a[i].code xor b[i].code) } == 0
}
