package edu.cs152.roomscout

import edu.cs152.roomscout.core.json
import java.io.BufferedWriter
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

/**
 * One recording on the phone: a folder with
 *   session.json  what recorded it (phone, lens, sizes)      events.jsonl  one line per saved frame / state / note
 *   f00001.jpg    the picture                                 f00001.d16    raw depth + confidence (if available)
 *   poses.csv     every camera frame's position and exposure  imu.csv       gyroscope and accelerometer
 * Everything is written on the phone first. The PC link only reads it, so losing the link loses nothing.
 */
class Recording(root: File, info: Map<String, Any?>) {
    val id: String = "s" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val dir: File = File(root, id).apply { mkdirs() }
    val startedMs: Long = System.currentTimeMillis()
    private val lock = Object()
    private val lines = ArrayList<String>()

    @Volatile
    var open = true
        private set
    private val eventFile: BufferedWriter = File(dir, "events.jsonl").bufferedWriter()
    private val poseFile: BufferedWriter = File(dir, "poses.csv").bufferedWriter()
    private val imuFile: BufferedWriter = File(dir, "imu.csv").bufferedWriter()

    // Saving runs on its own thread; if the phone falls behind, whole frames are skipped rather than piling up.
    private val saver = ThreadPoolExecutor(1, 1, 0, TimeUnit.SECONDS, ArrayBlockingQueue(4))

    init {
        File(dir, "session.json").writeText(json(info + mapOf("id" to id)))
        poseFile.write("t_ns,t_cam_ns,tx,ty,tz,qx,qy,qz,qw,tracking,exposure_ns,iso,focus_diopters\n")
        imuFile.write("sensor,t_ns,x,y,z\n")
        event(mapOf("type" to "start", "id" to id) + info)
    }

    fun event(e: Map<String, Any?>) {
        val line = json(e)
        synchronized(lock) {
            if (!open) return
            lines += line
            eventFile.write(line)
            eventFile.newLine()
            eventFile.flush()
            lock.notifyAll()
        }
    }

    fun count(): Int = synchronized(lock) { lines.size }
    fun pose(line: String) = synchronized(poseFile) { if (open) poseFile.write(line) }
    fun imu(line: String) = synchronized(imuFile) { if (open) imuFile.write(line) }

    /** Run a save job; false when the saver is too busy and the frame was skipped. */
    fun save(job: () -> Unit): Boolean = try {
        saver.execute { runCatching(job).onFailure { event(mapOf("type" to "error", "what" to it.toString())) } }
        true
    } catch (e: RejectedExecutionException) {
        false
    }

    /** Lines from `from` on; waits up to `waitMs` for new ones. Empty when nothing new came. */
    fun linesFrom(from: Int, waitMs: Long): List<String> = synchronized(lock) {
        if (lines.size <= from && open) lock.wait(waitMs)
        if (lines.size > from) ArrayList(lines.subList(from, lines.size)) else emptyList()
    }

    fun close() {
        if (!open) return
        saver.shutdown()
        saver.awaitTermination(10, TimeUnit.SECONDS)
        event(mapOf("type" to "end"))
        synchronized(lock) {
            open = false
            eventFile.close()
            lock.notifyAll()
        }
        synchronized(poseFile) { poseFile.close() }
        synchronized(imuFile) { imuFile.close() }
    }
}
