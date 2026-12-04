package edu.cs152.roomscout

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.os.Build
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import edu.cs152.roomscout.core.Advice
import edu.cs152.roomscout.core.CamPose
import edu.cs152.roomscout.core.Kind
import edu.cs152.roomscout.core.RoomMap
import java.util.Locale

data class HudState(
    val recording: Boolean,
    val seconds: Int,
    val keyframes: Int,
    val coveragePercent: Int,
    val walls: Int,
    val walkedM: Float,
    val blurPx: Float,
    val linked: Boolean,
    val linkText: String,
    val advice: Advice?,
    val map: RoomMap,
    val pose: CamPose?,
    val warm: Boolean,
)

class Hud(activity: Activity, onRecord: () -> Unit) {

    private val d = activity.resources.displayMetrics.density
    private fun dp(v: Float) = (v * d).toInt()

    private val mapView = MapView(activity)
    private val banner = LinearLayout(activity).apply {
        orientation = LinearLayout.HORIZONTAL
        setBackgroundColor(0xB3020306.toInt())
        gravity = Gravity.CENTER_VERTICAL
        setPadding(dp(10f), dp(10f), dp(12f), dp(10f))
    }
    private val kindBar = View(activity).apply {
        layoutParams = LinearLayout.LayoutParams(dp(4f), LinearLayout.LayoutParams.MATCH_PARENT).apply {
            marginEnd = dp(10f)
        }
    }
    private val turnArrow = TurnArrow(activity).apply {
        layoutParams = LinearLayout.LayoutParams(dp(40f), dp(40f)).apply { marginEnd = dp(8f) }
        visibility = View.GONE
    }
    private val adviceText = TextView(activity).apply {
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        setTextColor(Color.WHITE)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 22f)
        typeface = Typeface.create(Typeface.SANS_SERIF, 500, false)
        setShadowLayer(3f * d, 0f, 1.5f * d, 0xCC000000.toInt())
    }
    private val linkLine = TextView(activity).apply {
        setTextColor(0xFFC9D1DC.toInt())
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        typeface = Typeface.MONOSPACE
        setPadding(dp(14f), dp(4f), dp(12f), dp(6f))
        setBackgroundColor(0xB3020306.toInt())
    }
    private val warmLine = TextView(activity).apply {
        text = "phone is warm"
        setTextColor(0xFFF2B45A.toInt())
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        typeface = Typeface.MONOSPACE
        visibility = View.GONE
        setShadowLayer(2f * d, 0f, 1f * d, 0xAA000000.toInt())
    }
    private val timeLine = mono(activity)
    private val framesLine = mono(activity)
    private val coverLine = mono(activity)
    private val walkedLine = mono(activity)
    private val recordBtn = RecordButton(activity).apply {
        minimumWidth = dp(48f)
        minimumHeight = dp(48f)
        setOnClickListener { onRecord() }
    }

    val root: FrameLayout = FrameLayout(activity).apply {
        layoutParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT,
        )
        setBackgroundColor(Color.TRANSPARENT)
        isClickable = false
        isFocusable = false
    }

    init {
        banner.addView(kindBar)
        banner.addView(turnArrow)
        banner.addView(adviceText)

        val top = LinearLayout(activity).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP,
            )
            isClickable = false
            addView(banner, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ))
            addView(linkLine, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ))
        }

        val mapSize = (activity.resources.displayMetrics.widthPixels * 0.46f).toInt()
        mapView.layoutParams = FrameLayout.LayoutParams(mapSize, mapSize).apply {
            gravity = Gravity.BOTTOM or Gravity.START
            setMargins(dp(16f), dp(16f), dp(16f), dp(16f))
        }
        mapView.isClickable = false

        val stats = LinearLayout(activity).apply {
            setBackgroundColor(0x99020306.toInt())
            setPadding(dp(10f), dp(8f), dp(10f), dp(8f))
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.END
            isClickable = false
            for (line in listOf(warmLine, timeLine, framesLine, coverLine, walkedLine)) addView(line, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { gravity = Gravity.END })
            addView(recordBtn, LinearLayout.LayoutParams(dp(76f), dp(76f)).apply {
                gravity = Gravity.END
                topMargin = dp(8f)
            })
        }
        stats.layoutParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.BOTTOM or Gravity.END,
        ).apply { setMargins(dp(16f), dp(16f), dp(16f), dp(16f)) }

        root.addView(top)
        root.addView(mapView)
        root.addView(stats)

        root.setOnApplyWindowInsetsListener { v, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars())
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            } else {
                @Suppress("DEPRECATION")
                v.setPadding(
                    insets.systemWindowInsetLeft,
                    insets.systemWindowInsetTop,
                    insets.systemWindowInsetRight,
                    insets.systemWindowInsetBottom,
                )
            }
            insets
        }
        root.requestApplyInsets()
    }

    fun update(s: HudState) {
        root.post { applyState(s) }
    }

    private fun applyState(s: HudState) {
        val advice = s.advice
        adviceText.text = advice?.text ?: ""
        kindBar.setBackgroundColor(kindColor(advice?.kind))
        val turn = advice?.turn
        if (turn != null) {
            turnArrow.visibility = View.VISIBLE
            turnArrow.rotation = turn
        } else {
            turnArrow.visibility = View.GONE
        }
        linkLine.text = s.linkText
        warmLine.visibility = if (s.warm) View.VISIBLE else View.GONE
        val mm = s.seconds / 60
        val ss = s.seconds % 60
        timeLine.text = String.format(Locale.US, "%02d:%02d", mm, ss)
        framesLine.text = "${s.keyframes} frames"
        coverLine.text = "${s.coveragePercent}% of walls"
        walkedLine.text = String.format(Locale.US, "%.1f m walked", s.walkedM)
        recordBtn.recording = s.recording
        mapView.show(s.map, s.pose, s.advice)
    }

    private fun kindColor(kind: Kind?): Int = when (kind) {
        Kind.LOST, Kind.SLOW -> 0xFFFF6B6B.toInt()
        Kind.DARK, Kind.FILL -> 0xFFF2B45A.toInt()
        Kind.MESSAGE, Kind.SCOUT, Kind.CLOSE -> 0xFF4FE3FF.toInt()
        Kind.DONE -> 0xFF7EE0A1.toInt()
        null -> 0xFF4FE3FF.toInt()
    }

    private fun mono(ctx: Context) = TextView(ctx).apply {
        setTextColor(0xFFC9D1DC.toInt())
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
        typeface = Typeface.MONOSPACE
        gravity = Gravity.END
        setShadowLayer(2f * ctx.resources.displayMetrics.density, 0f, 1f * ctx.resources.displayMetrics.density, 0xAA000000.toInt())
    }

    private class TurnArrow(context: Context) : View(context) {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.FILL
            setShadowLayer(3f * resources.displayMetrics.density, 0f, 1f * resources.displayMetrics.density, 0xAA000000.toInt())
        }
        private val path = Path()

        override fun onDraw(canvas: Canvas) {
            val cx = width * 0.5f
            val cy = height * 0.5f
            val h = minOf(width, height) * 0.38f
            path.rewind()
            path.moveTo(cx, cy - h)
            path.lineTo(cx - h * 0.7f, cy + h * 0.55f)
            path.lineTo(cx + h * 0.7f, cy + h * 0.55f)
            path.close()
            canvas.drawPath(path, paint)
        }
    }

    private class RecordButton(context: Context) : View(context) {
        private val d = resources.displayMetrics.density
        private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            style = Paint.Style.STROKE
            strokeWidth = 3f * d
        }
        private val fill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = 0xFFFF3B30.toInt()
            style = Paint.Style.FILL
        }

        var recording: Boolean = false
            set(value) {
                field = value
                contentDescription = if (value) "Stop recording" else "Start recording"
                invalidate()
            }

        init {
            isClickable = true
            isFocusable = true
            contentDescription = "Start recording"
        }

        override fun onDraw(canvas: Canvas) {
            val cx = width * 0.5f
            val cy = height * 0.5f
            val r = minOf(width, height) * 0.5f - ring.strokeWidth
            if (recording) {
                val inset = r * 0.28f
                val rad = 8f * d
                canvas.drawRoundRect(cx - r + inset, cy - r + inset, cx + r - inset, cy + r - inset, rad, rad, fill)
            } else {
                canvas.drawCircle(cx, cy, r, ring)
                canvas.drawCircle(cx, cy, r * 0.42f, fill)
            }
        }
    }
}
