import React, { useEffect, useRef, useState } from 'react'
import { AlertCircle, Check, Info, X } from 'lucide-react'

function ToastItem({ toast, onDismiss }) {
  const [exiting, setExiting] = useState(false)
  const [exitDir, setExitDir] = useState('right') // right | left
  const [dragX, setDragX] = useState(0)
  const [dragging, setDragging] = useState(false)
  const [paused, setPaused] = useState(false)

  const pointerStartRef = useRef(null)
  const movedRef = useRef(false)
  const remainingRef = useRef(toast.duration || 3400)
  const startedAtRef = useRef(Date.now())
  const timerRef = useRef(null)

  const triggerDismiss = (dir = 'right') => {
    if (exiting) return
    setExitDir(dir)
    setExiting(true)
    clearTimeout(timerRef.current)
    setTimeout(() => onDismiss(toast.id), 240)
  }

  // Auto-dismiss timer with pause-on-hover / pause-on-drag
  useEffect(() => {
    if (exiting) return
    if (paused || dragging) {
      clearTimeout(timerRef.current)
      return
    }
    startedAtRef.current = Date.now()
    timerRef.current = setTimeout(() => {
      triggerDismiss('right')
    }, remainingRef.current)

    return () => {
      clearTimeout(timerRef.current)
      const elapsed = Date.now() - startedAtRef.current
      remainingRef.current = Math.max(250, remainingRef.current - elapsed)
    }
  }, [paused, dragging, exiting])

  const handlePointerDown = (e) => {
    // Don't hijack the close button click
    if (e.target.closest('.toast-close')) return
    pointerStartRef.current = e.clientX
    movedRef.current = false
    setDragging(true)
    e.currentTarget.setPointerCapture?.(e.pointerId)
  }

  const handlePointerMove = (e) => {
    if (!dragging || pointerStartRef.current === null) return
    const dx = e.clientX - pointerStartRef.current
    if (Math.abs(dx) > 5) movedRef.current = true
    setDragX(dx)
  }

  const handlePointerEnd = (e) => {
    if (!dragging) return
    setDragging(false)
    e.currentTarget.releasePointerCapture?.(e.pointerId)
    const dx = dragX
    pointerStartRef.current = null

    // Swipe past 55px -> fly out & dismiss
    if (Math.abs(dx) >= 55) {
      triggerDismiss(dx > 0 ? 'right' : 'left')
      return
    }
    // Simple click / tap (no drag) -> dismiss immediately!
    if (!movedRef.current) {
      triggerDismiss('right')
      return
    }
    // Small nudge -> spring back cleanly
    setDragX(0)
  }

  const Icon = toast.tone === 'success' ? Check : toast.tone === 'error' ? AlertCircle : Info

  const dragStyle =
    !exiting && (dragging || dragX !== 0)
      ? {
          transform: `translate3d(${dragX}px, 0, 0) scale(${1 - Math.min(Math.abs(dragX) / 600, 0.06)})`,
          opacity: Math.max(0.18, 1 - Math.abs(dragX) / 190),
          transition: dragging ? 'none' : 'transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.2s ease',
        }
      : undefined

  return (
    <div
      role="status"
      className={`toast-item ${toast.tone || 'info'} ${exiting ? `exiting-${exitDir}` : ''}`}
      style={dragStyle}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      title="Click or swipe to dismiss"
    >
      <span className="toast-icon">
        <Icon size={14} />
      </span>
      <span className="toast-msg">{toast.message}</span>
      <button
        type="button"
        className="toast-close"
        aria-label="Dismiss notification"
        onClick={(e) => {
          e.stopPropagation()
          triggerDismiss('right')
        }}
      >
        <X size={13} />
      </button>
      <span
        className={`toast-progress ${paused || dragging ? 'paused' : ''}`}
        style={{ animationDuration: `${toast.duration || 3400}ms` }}
      />
    </div>
  )
}

export default function ToastStack({ toasts, onDismiss }) {
  if (!toasts || toasts.length === 0) return null
  return (
    <div className="toast-stack" aria-live="polite">
      {toasts.map((t) => (
        <ToastItem key={t.id} toast={t} onDismiss={onDismiss} />
      ))}
    </div>
  )
}
