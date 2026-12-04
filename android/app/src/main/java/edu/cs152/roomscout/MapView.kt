package edu.cs152.roomscout

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import edu.cs152.roomscout.core.Advice
import edu.cs152.roomscout.core.CELL
import edu.cs152.roomscout.core.CamPose
import edu.cs152.roomscout.core.Cover
import edu.cs152.roomscout.core.RoomMap
import edu.cs152.roomscout.core.SIZE
import edu.cs152.roomscout.core.V3
import edu.cs152.roomscout.core.cellOf
import edu.cs152.roomscout.core.cover
import edu.cs152.roomscout.core.headingDeg
import edu.cs152.roomscout.core.indexOf
import edu.cs152.roomscout.core.inside
import edu.cs152.roomscout.core.isWall
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.atan2

class MapView(context: Context) : View(context) {

    private data class Snap(val map: RoomMap, val pose: CamPose?, val advice: Advice?)

    @Volatile private var snap: Snap? = null

    private val d = resources.displayMetrics.density
    private val corner = 14f * d
    private val pathStroke = 2f * d
    private val borderStroke = 1f * d
    private val ringR = 7f * d
    private val phoneH = 9f * d
    private val arrowLen = 10f * d

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xCC020306.toInt(); style = Paint.Style.FILL }
    private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x33A0BEFF; style = Paint.Style.STROKE; strokeWidth = borderStroke
    }
    private val cellPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val pathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF8C95A8.toInt(); style = Paint.Style.STROKE; strokeWidth = pathStroke
        strokeJoin = Paint.Join.ROUND; strokeCap = Paint.Cap.ROUND
    }
    private val phonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFFFFFFF.toInt(); style = Paint.Style.FILL }
    private val ringPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFFFFFF.toInt(); style = Paint.Style.STROKE; strokeWidth = 2f * d
    }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFFFFFFFF.toInt(); style = Paint.Style.FILL }

    private val clipPath = Path()
    private val phonePath = Path()
    private val arrowPath = Path()

    fun show(map: RoomMap, pose: CamPose?, advice: Advice?) {
        snap = Snap(map, pose, advice)
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        clipPath.rewind()
        clipPath.addRoundRect(0f, 0f, w, h, corner, corner, Path.Direction.CW)
        canvas.save()
        canvas.clipPath(clipPath)

        canvas.drawRect(0f, 0f, w, h, bgPaint)

        val s = snap
        if (s != null) drawMap(canvas, w, h, s)

        canvas.restore()
        canvas.drawRoundRect(borderStroke * 0.5f, borderStroke * 0.5f, w - borderStroke * 0.5f, h - borderStroke * 0.5f, corner, corner, borderPaint)
    }

    private fun drawMap(canvas: Canvas, w: Float, h: Float, s: Snap) {
        val map = s.map
        val pose = s.pose
        val phone = pose?.p ?: map.path.lastOrNull() ?: V3(0f, 0f, 0f)
        val heading = if (pose != null) headingDeg(pose.forward) else 0f
        val rad = Math.toRadians(heading.toDouble())
        val sinH = sin(rad).toFloat()
        val cosH = cos(rad).toFloat()
        // screen up = forward (sin, -cos); screen right = (cos, sin)
        val fx = sinH
        val fz = -cosH
        val rx = cosH
        val rz = sinH

        val cx = w * 0.5f
        val cy = h * 0.5f
        val side = min(w, h)
        val m2p = side / 10f
        val cellPx = CELL * m2p
        val half = cellPx * 0.5f

        fun toScreen(wx: Float, wz: Float, out: FloatArray) {
            val dx = wx - phone.x
            val dz = wz - phone.z
            val right = dx * rx + dz * rz
            val forward = dx * fx + dz * fz
            out[0] = cx + right * m2p
            out[1] = cy - forward * m2p
        }

        val tmp = FloatArray(2)
        val reach = 5.5f
        val reach2 = reach * reach
        val cx0 = max(0, cellOf(phone.x - reach))
        val cx1 = min(SIZE - 1, cellOf(phone.x + reach))
        val cz0 = max(0, cellOf(phone.z - reach))
        val cz1 = min(SIZE - 1, cellOf(phone.z + reach))

        for (cz in cz0..cz1) {
            for (cxCell in cx0..cx1) {
                if (!inside(cxCell, cz)) continue
                val wx = (cxCell - SIZE / 2 + 0.5f) * CELL
                val wz = (cz - SIZE / 2 + 0.5f) * CELL
                val ddx = wx - phone.x
                val ddz = wz - phone.z
                if (ddx * ddx + ddz * ddz > reach2) continue
                val i = indexOf(cxCell, cz)
                val wall = map.isWall(i)
                if (!wall && map.floor[i] < 3) continue
                toScreen(wx, wz, tmp)
                if (wall) {
                    cellPaint.color = when (map.cover(i)) {
                        Cover.WEAK -> 0xFFFF6B6B.toInt()
                        Cover.FAIR -> 0xFFF2B45A.toInt()
                        Cover.GOOD -> 0xFF4FE3FF.toInt()
                        Cover.UNKNOWN -> 0xFF1E2A38.toInt()
                    }
                } else {
                    cellPaint.color = 0xFF1E2A38.toInt()
                }
                canvas.drawRect(tmp[0] - half, tmp[1] - half, tmp[0] + half, tmp[1] + half, cellPaint)
            }
        }

        val path = map.path
        if (path.size >= 2) {
            toScreen(path[0].x, path[0].z, tmp)
            var x0 = tmp[0]
            var y0 = tmp[1]
            for (n in 1 until path.size) {
                toScreen(path[n].x, path[n].z, tmp)
                canvas.drawLine(x0, y0, tmp[0], tmp[1], pathPaint)
                x0 = tmp[0]
                y0 = tmp[1]
            }
        }

        phonePath.rewind()
        phonePath.moveTo(cx, cy - phoneH)
        phonePath.lineTo(cx - phoneH * 0.65f, cy + phoneH * 0.55f)
        phonePath.lineTo(cx + phoneH * 0.65f, cy + phoneH * 0.55f)
        phonePath.close()
        canvas.drawPath(phonePath, phonePaint)

        val target = s.advice?.target
        if (target != null) {
            toScreen(target.x, target.z, tmp)
            val sx = tmp[0]
            val sy = tmp[1]
            if (sx >= 0f && sx <= w && sy >= 0f && sy <= h) {
                canvas.drawCircle(sx, sy, ringR, ringPaint)
            } else {
                drawEdgeArrow(canvas, cx, cy, w, h, sx, sy)
            }
        }
    }

    private fun drawEdgeArrow(canvas: Canvas, cx: Float, cy: Float, w: Float, h: Float, sx: Float, sy: Float) {
        val margin = 12f * d
        var dx = sx - cx
        var dy = sy - cy
        val len = hypot(dx.toDouble(), dy.toDouble()).toFloat()
        if (len < 1e-3f) return
        dx /= len
        dy /= len
        val hx = w * 0.5f - margin
        val hy = h * 0.5f - margin
        val tx = if (dx == 0f) Float.POSITIVE_INFINITY else hx / kotlin.math.abs(dx)
        val ty = if (dy == 0f) Float.POSITIVE_INFINITY else hy / kotlin.math.abs(dy)
        val t = min(tx, ty)
        val ex = cx + dx * t
        val ey = cy + dy * t
        val ang = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat() + 90f
        canvas.save()
        canvas.translate(ex, ey)
        canvas.rotate(ang)
        arrowPath.rewind()
        arrowPath.moveTo(0f, -arrowLen)
        arrowPath.lineTo(-arrowLen * 0.55f, arrowLen * 0.45f)
        arrowPath.lineTo(arrowLen * 0.55f, arrowLen * 0.45f)
        arrowPath.close()
        canvas.drawPath(arrowPath, arrowPaint)
        canvas.restore()
    }
}
