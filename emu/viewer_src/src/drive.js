// Only command inputs. No changes to pose, forces or controller memory.
export function guidance(x, y, heading, center, speed) {
  const look = 0.64;
  const error = Math.atan2(center(x + look) - y, look) - heading;
  const turn = Math.atan2(Math.sin(error), Math.cos(error));
  return { vx: speed * Math.max(0.28, Math.cos(turn)), yaw: Math.max(-0.85, Math.min(0.85, 1.8 * turn)) };
}

export function stick(pad, select, start) {
  const keys = new Set();
  let pointer = null,
    x = 0,
    y = 0;
  function move(a, b) {
    const r = Math.max(1, Math.hypot(a, b));
    x = a / r;
    y = b / r;
    pad.firstElementChild.style.transform = 'translate(' + x * 100 + '%,' + y * 100 + '%)';
  }
  function release() {
    pointer = null;
    keys.clear();
    move(0, 0);
  }
  function drag(e) {
    if (e.pointerId !== pointer) return;
    const b = pad.getBoundingClientRect();
    move(3 * ((e.clientX - b.left) / b.width - 0.5), 3 * ((e.clientY - b.top) / b.height - 0.5));
  }
  pad.onpointerdown = (e) => {
    if (pointer !== null) return;
    select.value = 'manual';
    pointer = e.pointerId;
    pad.setPointerCapture(pointer);
    drag(e);
    start();
  };
  pad.onpointermove = drag;
  pad.onpointerup =
    pad.onlostpointercapture =
    pad.onpointercancel =
      (e) => {
        if (e.pointerId === pointer) release();
      };
  function key(e) {
    if (!['KeyW', 'KeyS', 'KeyA', 'KeyD'].includes(e.code) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.type === 'keydown') {
      if (e.repeat) return;
      select.value = 'manual';
      keys.add(e.code);
      start();
    } else if (!keys.delete(e.code)) return;
    move(keys.has('KeyD') - keys.has('KeyA'), keys.has('KeyS') - keys.has('KeyW'));
  }
  window.addEventListener('keydown', key);
  window.addEventListener('keyup', key);
  window.addEventListener('blur', release);
  select.onchange = release;
  return { release, read: (speed) => ({ vx: -speed * y, yaw: -1.35 * x }) };
}
