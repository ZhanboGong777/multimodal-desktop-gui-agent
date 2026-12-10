"""Exercise real project input on a disposable Tk window and attest its exit."""

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

LABEL = 'ACCEPTANCE LAB'
CONFIRMED_LABEL = 'MARKED OK'
SAMPLE = 'week8 proof 731'


def emit(event, **details):
    print(json.dumps({'event': event, 'time_ns': time.time_ns(), **details}), flush=True)


def use_physical_coordinates():
    if sys.platform == 'win32':
        import ctypes

        api = ctypes.windll.user32
        api.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        api.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2


def fixture(title):
    import tkinter as tk

    if sys.platform == 'win32':
        import ctypes

        # The fixture checks ASCII keystrokes without altering the user's input mode.
        ctypes.windll.imm32.ImmDisableIME(0)
    root = tk.Tk()
    root.title(title)
    root.geometry('640x420+95+95')
    root.resizable(False, False)
    root.configure(background='white')
    root.attributes('-topmost', True)
    status = tk.Label(root, text=LABEL, font=('DejaVu Sans', 23, 'bold'), bg='white')
    status.pack(pady=13)

    def marked():
        status.configure(text=CONFIRMED_LABEL)
        emit('clicked')

    mark = tk.Button(root, text='Mark control', command=marked, padx=18)
    mark.pack(pady=5)
    value = tk.StringVar()
    entry = tk.Entry(root, width=35, font=('DejaVu Sans', 15), textvariable=value)
    entry.pack(pady=12)
    entry.bind('<FocusIn>', lambda _: emit('entry_focused'))

    def report_text(*_):
        if value.get() == SAMPLE:
            emit('typed', text=value.get())

    value.trace_add('write', report_text)
    canvas = tk.Canvas(root, width=420, height=175, background='#e1ecff', highlightthickness=0)
    canvas.pack(pady=8)
    canvas.create_rectangle(16, 44, 131, 135, fill='#335d96', outline='')
    canvas.create_rectangle(289, 44, 404, 135, fill='#176b5b', outline='')
    canvas.create_text(73, 87, text='DRAG START', fill='white', font=('DejaVu Sans', 11, 'bold'))
    canvas.create_text(346, 87, text='DROP HERE', fill='white', font=('DejaVu Sans', 11, 'bold'))
    pressed = False

    def down(event):
        nonlocal pressed
        pressed = 16 <= event.x <= 131 and 44 <= event.y <= 135

    def up(event):
        nonlocal pressed
        if pressed and 289 <= event.x <= 404 and 44 <= event.y <= 135:
            emit('dragged', x=event.x, y=event.y)
        pressed = False

    def wheel(event):
        delta = event.delta if sys.platform == 'win32' else (1 if event.num == 4 else -1)
        if delta:
            emit('scrolled', direction='up' if delta > 0 else 'down', delta=delta)

    canvas.bind('<ButtonPress-1>', down)
    canvas.bind('<ButtonRelease-1>', up)
    if sys.platform == 'win32':
        root.bind_all('<MouseWheel>', wheel)
    else:
        canvas.bind('<Button-4>', wheel)
        canvas.bind('<Button-5>', wheel)

    def close():
        emit('window_closed', tk_window_id=root.winfo_id())
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    root.update()
    root.lift()
    root.focus_force()
    root.update()

    def center(widget):
        return [widget.winfo_rootx() + widget.winfo_width() // 2,
                widget.winfo_rooty() + widget.winfo_height() // 2]

    x, y = canvas.winfo_rootx(), canvas.winfo_rooty()
    emit('ready', pid=os.getpid(), tk_window_id=root.winfo_id(),
         region=[root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()],
         mark=center(mark), entry=center(entry), scroll=[x + 210, y + 32],
         drag_start=[x + 73, y + 87], drag_end=[x + 346, y + 87])
    root.mainloop()


def windows_window(ready, process, points):
    import ctypes
    from ctypes import wintypes

    api = ctypes.windll.user32
    api.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    api.GetAncestor.restype = wintypes.HWND
    api.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    api.GetForegroundWindow.restype = wintypes.HWND
    api.WindowFromPoint.argtypes = [wintypes.POINT]
    api.WindowFromPoint.restype = wintypes.HWND
    active = api.GetForegroundWindow()
    target = api.GetAncestor(ready['tk_window_id'], 2)
    pid = wintypes.DWORD()
    api.GetWindowThreadProcessId(active, ctypes.byref(pid))
    if not active or active != target or pid.value != process.pid:
        raise RuntimeError('The disposable test window is not the active Windows window')
    for point in points:
        hit = api.WindowFromPoint(wintypes.POINT(*point))
        if api.GetAncestor(hit, 2) != target:
            raise RuntimeError('The planned point does not hit the disposable test window')
    api.GetDpiForWindow.argtypes = [wintypes.HWND]
    return {'pid': pid.value, 'window_id': active, 'dpi': api.GetDpiForWindow(active)}


def focused_window(title, ready, process, points=()):
    if process.poll() is not None:
        raise RuntimeError('The fixture has already exited')
    if sys.platform == 'win32':
        return windows_window(ready, process, points)
    from Xlib.display import Display

    active = int(subprocess.check_output(['xdotool', 'getactivewindow'], text=True, timeout=2))
    display = Display()
    try:
        # Tk reports its client XID. Follow it through its window-manager wrapper.
        client = display.create_resource_object('window', ready['tk_window_id'])
        desktop = display.screen().root
        wrapper = client
        while wrapper.id not in {active, desktop.id}:
            wrapper = wrapper.query_tree().parent
        if wrapper.id != active or wrapper.get_wm_name() != title:
            raise RuntimeError('The launched test window is not active on the isolated X display')
        origin = desktop.translate_coords(client, 0, 0)
        size = client.get_geometry()
        left, top, width, height = origin.x, origin.y, size.width, size.height
        if [left, top, width, height] != ready['region']:
            raise RuntimeError('The disposable fixture moved on the isolated X display')
        if any(not (left <= x < left + width and top <= y < top + height) for x, y in points):
            raise RuntimeError('The planned point is outside the disposable fixture')
    finally:
        display.close()
    return {'pid': process.pid, 'window_id': active}


def window_destroyed(window_id):
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes

        api = ctypes.windll.user32
        api.IsWindow.argtypes = [wintypes.HWND]
        return not api.IsWindow(window_id)
    from Xlib.display import Display
    from Xlib.error import BadDrawable, BadWindow

    display = Display()
    try:
        display.create_resource_object('window', window_id).get_geometry()
    except (BadDrawable, BadWindow):
        return True
    finally:
        display.close()
    return False


def visible_words(labels):
    return ' '.join(re.findall(r'[A-Za-z]+', ' '.join(labels))).casefold()


def build_observation(frame, ocr, observation_id, image_path=None):
    from gui_agent.runtime.schemas import ElementRef, ObservationSnapshot

    return ObservationSnapshot(
        observation_id=observation_id, captured_at=frame.captured_at,
        screen_info=frame.screen_info, image_path=image_path,
        elements=[ElementRef(element_id=f'{observation_id}-e{i:03}', text=element.text,
                             bounding_box=element.bounding_box, center=element.bounding_box.center,
                             confidence=element.confidence)
                  for i, element in enumerate(ocr.elements)],
        ocr_engine=ocr.engine, errors=ocr.errors,
    )


def plan_mark(endpoint, initial, fresh_snapshot, report):
    from gui_agent.models.openai_compatible import OpenAICompatibleClient
    from gui_agent.planning.planner import TaskPlanner
    from gui_agent.planning.target_bindings import derive_target_bindings
    from gui_agent.runtime.action_adapter import ActionAdapter
    from gui_agent.runtime.observation import describe_elements

    model = 'qwen3-vl:8b-instruct'
    client = OpenAICompatibleClient(model_name=model, base_url=endpoint, api_key='ollama-local',
                                    max_retries=0, max_tokens=800, timeout_seconds=60)
    planner = TaskPlanner(client, max_steps=1, max_format_retries=0)
    result = planner.plan('Click the visible Mark control button once. Use its visible element ID.',
                          context={'observation_id': initial.observation_id,
                                   'visible_text': describe_elements(initial),
                                   'target_bindings': derive_target_bindings(initial)},
                          image_path=initial.image_path, task_id='native-test-mark')
    report['model_requests'] = result.attempts
    report['model_name'] = model
    report['model_plan'] = result.plan.as_dict() if result.plan else None
    if not result.ok or len(result.plan.steps) != 1:
        raise RuntimeError(result.error or 'The model did not return one action')
    step = result.plan.steps[0]
    if step.action_type != 'click' or (step.target_text or '').casefold() != 'mark control':
        raise RuntimeError('The model did not choose the authorized test button')
    resolved = ActionAdapter().resolve(step, fresh_snapshot())
    report['model_target'] = resolved.model_dump(mode='json', exclude_none=True)
    return resolved.action


def run(output, model_endpoint):
    import mss

    from gui_agent.config import ControlConfig, OcrConfig
    from gui_agent.control.executor import ActionExecutor
    from gui_agent.control.safety import redact_result
    from gui_agent.coordinates import screenshot_to_control
    from gui_agent.perception.capture import CaptureRegion, capture_region
    from gui_agent.perception.ocr import create_ocr_engine
    from gui_agent.schemas import DesktopAction, Point

    output.mkdir(parents=True, exist_ok=False)
    title = f'Week8 test {uuid.uuid4().hex}'
    process = subprocess.Popen([sys._base_executable, __file__, '--fixture', title], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, text=True, encoding='utf-8')
    pending = queue.Queue()
    events = []
    actions = []
    report = {'platform': sys.platform, 'status': 'failed', 'model_requests': 0,
              'fixture_pid': process.pid, 'events': events, 'actions': actions}

    def collect():
        for line in process.stdout:
            pending.put(json.loads(line))

    def expect(name, timeout=5, after_ns=0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                event = pending.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise RuntimeError(f'No {name} event from the test window') from exc
            events.append(event)
            if event['event'] == name and event['time_ns'] >= after_ns:
                return event
        raise RuntimeError(f'No {name} event from the test window')

    threading.Thread(target=collect, daemon=True).start()
    try:
        ready = expect('ready', 12)
        if ready['pid'] != process.pid:
            raise RuntimeError('The fixture PID does not match the launched process')
        report['window'] = focused_window(title, ready, process)
        region = CaptureRegion(*ready['region'])
        capture = capture_region(region)
        focused_window(title, ready, process)
        engine = create_ocr_engine(OcrConfig(engine='tesseract', tesseract_profile='screen')).engine
        ocr = engine.recognize(capture.image)
        labels = [element.text for element in ocr.elements]
        report['ocr_labels'] = labels
        report['ocr_engine'] = ocr.engine
        report['ocr_errors'] = ocr.errors
        report['screen_info'] = capture.screen_info.model_dump()
        with mss.MSS() as session:
            fields = ('left', 'top', 'width', 'height', 'is_primary')
            report['monitors'] = [{key: monitor.get(key) for key in fields}
                                  for monitor in session.monitors[1:]]
        if LABEL.casefold() not in visible_words(labels):
            raise RuntimeError('OCR did not identify the test-window label')
        capture.image.save(output/'fixture_before.png')
        executor = ActionExecutor(ControlConfig(countdown_seconds=0), screen=capture.screen_info)

        def place(key):
            x, y = ready[key]
            position = screenshot_to_control(Point(x=x-region.left, y=y-region.top), capture.screen_info)
            if (position.x, position.y) != (x, y):
                raise RuntimeError('The captured point does not agree with the fixture geometry')
            return position

        def send(action):
            window = focused_window(title, ready, process, [(p.x, p.y) for p in action.points])
            started = time.time_ns()
            result = executor.execute(action, dry_run=False)
            actions.append({'window': window, 'dispatch_started_ns': started,
                            'receipt': redact_result(result)})
            if not result.success or result.dry_run:
                raise RuntimeError(result.error or 'No actual input was dispatched')
            return started

        if model_endpoint:
            initial = build_observation(capture, ocr, 'obs-0001', str(output/'fixture_before.png'))

            def fresh_snapshot():
                focused_window(title, ready, process)
                frame = capture_region(region)
                focused_window(title, ready, process)
                return build_observation(frame, engine.recognize(frame.image), 'obs-0002')

            send(plan_mark(model_endpoint, initial, fresh_snapshot, report))
        else:
            send(DesktopAction(action_type='click', **place('mark').model_dump()))
        expect('clicked')
        focused_window(title, ready, process)
        after = capture_region(region)
        focused_window(title, ready, process)
        report['ocr_after_mark'] = [element.text for element in engine.recognize(after.image).elements]
        if CONFIRMED_LABEL.casefold() not in visible_words(report['ocr_after_mark']):
            raise RuntimeError('A fresh screenshot did not confirm the changed visual state')
        after.image.save(output/'fixture_after_mark.png')
        send(DesktopAction(action_type='click', **place('entry').model_dump()))
        expect('entry_focused')
        send(DesktopAction(action_type='type_text', text=SAMPLE))
        expect('typed')
        scroll_started = send(DesktopAction(action_type='scroll', scroll_amount=-2,
                                            **place('scroll').model_dump()))
        expected_delta = -240 if sys.platform == 'win32' else -2
        delta = 0
        while delta > expected_delta:
            observed = expect('scrolled', after_ns=scroll_started)['delta']
            if observed >= 0:
                raise RuntimeError('The fixture received the opposite scroll direction')
            delta += observed
        if delta != expected_delta:
            raise RuntimeError('The fixture received a different scroll distance')
        report['confirmed_scroll_delta'] = delta
        send(DesktopAction(action_type='drag', start=place('drag_start'), end=place('drag_end')))
        expect('dragged')
        send(DesktopAction(action_type='hotkey', keys=['alt', 'f4']))
        expect('window_closed')
        report['fixture_exit_code'] = process.wait(timeout=6)
        report['window_destroyed'] = window_destroyed(report['window']['window_id'])
        if report['fixture_exit_code'] != 0 or not report['window_destroyed']:
            raise RuntimeError('The test window and its process did not close cleanly')
        report['status'] = 'success'
    except Exception as exc:  # noqa: BLE001 - retain failures from platform backends
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if process.poll() is None:
            process.terminate()
            report['cleanup_exit_code'] = process.wait(timeout=6)
        (output/'result.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report))
    return int(report['status'] != 'success')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--fixture', help=argparse.SUPPRESS)
    modes.add_argument('--execute', action='store_true', help='Input only into the new test window')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--model-endpoint', help='Optional local Ollama OpenAI-compatible URL')
    args = parser.parse_args()
    if sys.platform not in ('win32', 'linux'):
        parser.error('This fixture supports Windows and isolated Linux X11')
    use_physical_coordinates()
    if args.fixture:
        fixture(args.fixture)
        return 0
    if args.out is None:
        parser.error('--execute requires --out')
    if sys.platform == 'linux' and os.environ.get('WEEK8_ISOLATED_X11') != '1':
        parser.error('Use an isolated Xvfb display and set WEEK8_ISOLATED_X11=1')
    if args.model_endpoint:
        address = urlsplit(args.model_endpoint)
        local_hosts = {'localhost', '127.0.0.1', '::1', 'host.docker.internal'}
        if (address.scheme != 'http' or address.hostname not in local_hosts
                or address.username is not None or address.path.rstrip('/') != '/v1'
                or address.query or address.fragment):
            parser.error('--model-endpoint must be a local Ollama HTTP /v1 endpoint')
    return run(args.out, args.model_endpoint)


if __name__ == '__main__':
    raise SystemExit(main())
