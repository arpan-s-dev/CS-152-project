package edu.cs152.roomscout

import edu.cs152.roomscout.core.V3
import edu.cs152.roomscout.core.json
import edu.cs152.roomscout.core.safeName
import edu.cs152.roomscout.core.sameSecret
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.OutputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/** The newest live picture; only produced while somebody is watching. */
class LiveFeed {
    private val lock = Object()
    private var jpeg: ByteArray? = null
    private var number = 0L
    private val watchers = AtomicInteger(0)

    fun wanted() = watchers.get() > 0
    fun publish(b: ByteArray) = synchronized(lock) { jpeg = b; number++; lock.notifyAll() }

    /** Calls `send` with each new picture until it throws (the watcher left). */
    fun watch(send: (ByteArray) -> Unit) {
        watchers.incrementAndGet()
        try {
            var seen = 0L
            while (true) {
                val next = synchronized(lock) {
                    if (number == seen) lock.wait(2000)
                    if (number != seen) { seen = number; jpeg } else null
                }
                if (next != null) send(next) else send(ByteArray(0))        // an empty part keeps a dead link noticed
            }
        } finally {
            watchers.decrementAndGet()
        }
    }
}

/**
 * A tiny web server that listens only on the phone itself (127.0.0.1). The PC reaches it through adb's encrypted tunnel,
 * so nothing is open on the Wi-Fi. Every request needs the pairing code, so other apps on the phone cannot use it either.
 */
class Link(private val engine: Engine, private val code: String, private val setRecording: (Boolean) -> Unit) {
    private val pool = Executors.newCachedThreadPool()
    private var server: ServerSocket? = null
    @Volatile private var lastSeen = 0L
    @Volatile private var wrong = 0
    @Volatile private var lockedUntil = 0L

    fun linked() = System.currentTimeMillis() - lastSeen < 3000

    fun start() {
        pool.execute {
            try {
                val s = ServerSocket(PORT, 20, InetAddress.getByName("127.0.0.1"))
                server = s
                while (true) {
                    val c = s.accept()
                    pool.execute { runCatching { c.use(::serve) } }
                }
            } catch (e: Exception) {
                android.util.Log.w("RoomScout", "link stopped: $e")
            }
        }
    }

    fun stop() {
        runCatching { server?.close() }
        pool.shutdownNow()
    }

    private fun serve(c: Socket) {
        c.soTimeout = 15_000
        c.tcpNoDelay = true
        val input = BufferedInputStream(c.getInputStream())
        val out = c.getOutputStream()
        val first = line(input)?.split(" ") ?: return
        if (first.size < 2) return
        val headers = generateSequence { line(input)?.takeIf { it.isNotEmpty() } }.take(50)
            .associate { it.substringBefore(":").trim().lowercase() to it.substringAfter(":").trim() }
        val now = System.currentTimeMillis()
        if (now < lockedUntil) return reply(out, 429, mapOf("error" to "wait"))
        if (!sameSecret(headers["x-pair"] ?: "", code)) {
            if (++wrong >= 5) { wrong = 0; lockedUntil = now + 10_000 }
            return reply(out, 403, mapOf("error" to "pairing code"))
        }
        wrong = 0
        lastSeen = now
        val path = first[1].substringBefore("?")
        val q = first[1].substringAfter("?", "").split("&").filter { "=" in it }.associate { it.substringBefore("=") to it.substringAfter("=") }
        val body = if (first[0] == "POST") body(input, (headers["content-length"] ?: "0").toIntOrNull() ?: 0) else JSONObject()
        val parts = path.trim('/').split("/")
        when {
            path == "/status" -> reply(out, 200, engine.state())
            path == "/map" -> reply(out, 200, engine.mapJson())
            path == "/sessions" -> reply(out, 200, engine.sessions())
            path == "/live.mjpg" -> mjpeg(out, engine.live)
            path == "/wide.mjpg" -> mjpeg(out, engine.liveWide)
            path == "/say" -> { say(body); reply(out, 200, mapOf("ok" to true)) }
            path == "/record" -> { setRecording(body.optBoolean("on")); reply(out, 200, mapOf("ok" to true)) }
            path == "/events" -> events(out, q["session"] ?: "", q["from"]?.toIntOrNull() ?: 0)
            parts.size == 3 && parts[0] == "file" -> file(out, parts[1], parts[2])
            parts.size == 2 && parts[0] == "list" -> list(out, parts[1])
            else -> reply(out, 404, mapOf("error" to "not found"))
        }
    }

    private fun say(b: JSONObject) {
        val target = if (b.has("x") && b.has("z")) V3(b.getDouble("x").toFloat(), 0f, b.getDouble("z").toFloat()) else null
        engine.say(b.optString("text").ifBlank { null }, target)
    }

    /** New event lines of a session; waits a little when there are none yet, so the PC can follow live. */
    private fun events(out: OutputStream, id: String, from: Int) {
        val dir = engine.folder(id) ?: return reply(out, 404, mapOf("error" to "no such session"))
        val rec = engine.recording
        val lines = if (rec != null && rec.id == id) rec.linesFrom(from, 1500)
        else File(dir, "events.jsonl").takeIf { it.exists() }?.readLines()?.drop(from) ?: emptyList()
        val b = lines.joinToString("") { it + "\n" }.toByteArray()
        head(out, 200, "application/x-ndjson", b.size.toLong(), "X-Open: ${rec?.id == id}\r\n")
        out.write(b)
        out.flush()
    }

    private fun list(out: OutputStream, id: String) {
        val dir = engine.folder(id) ?: return reply(out, 404, mapOf("error" to "no such session"))
        reply(out, 200, (dir.listFiles() ?: emptyArray()).filter { safeName(it.name) }.sortedBy { it.name }
            .map { mapOf("name" to it.name, "bytes" to it.length()) })
    }

    private fun file(out: OutputStream, id: String, name: String) {
        val f = if (safeName(name)) engine.folder(id)?.let { File(it, name) }?.takeIf { it.isFile } else null
        if (f == null) return reply(out, 404, mapOf("error" to "no such file"))
        head(out, 200, "application/octet-stream", f.length())
        f.inputStream().use { it.copyTo(out, 1 shl 16) }
        out.flush()
    }

    private fun mjpeg(out: OutputStream, feed: LiveFeed) {
        out.write("HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\nCache-Control: no-store\r\n\r\n".toByteArray())
        feed.watch { b ->
            lastSeen = System.currentTimeMillis()
            if (b.isEmpty()) out.write("\r\n".toByteArray())
            else {
                out.write("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${b.size}\r\n\r\n".toByteArray())
                out.write(b)
                out.write("\r\n".toByteArray())
            }
            out.flush()
        }
    }

    private fun reply(out: OutputStream, status: Int, data: Any?) {
        val b = json(data).toByteArray()
        head(out, status, "application/json", b.size.toLong())
        out.write(b)
        out.flush()
    }

    private fun head(out: OutputStream, status: Int, type: String, size: Long, extra: String = "") =
        out.write("HTTP/1.1 $status OK\r\nContent-Type: $type\r\nContent-Length: $size\r\nCache-Control: no-store\r\n${extra}Connection: close\r\n\r\n".toByteArray())

    private fun line(i: BufferedInputStream): String? {
        val b = StringBuilder()
        while (b.length < 4096) {
            val c = i.read()
            if (c < 0) return if (b.isEmpty()) null else b.toString()
            if (c == '\n'.code) return b.toString().trimEnd('\r')
            b.append(c.toChar())
        }
        return null
    }

    private fun body(i: BufferedInputStream, size: Int): JSONObject {
        val b = ByteArray(size.coerceIn(0, 4096))
        var n = 0
        while (n < b.size) {
            val r = i.read(b, n, b.size - n)
            if (r < 0) break
            n += r
        }
        return runCatching { JSONObject(String(b, 0, n)) }.getOrDefault(JSONObject())
    }

    companion object {
        const val PORT = 8160
    }
}
