from utils_python.utils_aligner import VertexAlignerGUI


class _DummyApplication:
    def __init__(self):
        self.quit_calls = 0

    def quit(self):
        self.quit_calls += 1


class _DummyScene:
    def __init__(self):
        self.clear_calls = 0

    def clear_geometry(self):
        self.clear_calls += 1


class _DummySceneWidget:
    def __init__(self):
        self.scene = _DummyScene()


def test_window_close_quits_open3d_application():
    aligner = VertexAlignerGUI.__new__(VertexAlignerGUI)
    aligner._closed = False
    aligner._on_complete_callback = None
    aligner._completion_emitted = False
    aligner.app = _DummyApplication()
    aligner.scene_widget = _DummySceneWidget()
    aligner.target_cloud = object()
    aligner.working_cloud = object()
    aligner.coordinate_frame = object()

    assert aligner._on_close() is True
    assert aligner._closed is True
    assert aligner.app.quit_calls == 1
    assert aligner.scene_widget.scene.clear_calls == 1

    # Re-entrant callbacks triggered by app.quit() must remain harmless.
    assert aligner._on_close() is True
    assert aligner.app.quit_calls == 1


def test_apply_publishes_result_before_closing_native_gui():
    events = []
    aligner = VertexAlignerGUI.__new__(VertexAlignerGUI)
    aligner.working_vertices = __import__('numpy').array([[1.0, 2.0, 3.0]])
    aligner.translation = [0.1, 0.2, 0.3]
    aligner.rotation = [0.0, 0.0, 0.5]
    aligner.scale = 1.2
    aligner._completion_emitted = False
    aligner._on_complete_callback = lambda vertices, transform: events.append(
        ("saved", vertices, transform)
    )
    aligner.close = lambda: events.append(("closed",))

    aligner.apply_transformation()

    assert [event[0] for event in events] == ["saved", "closed"]
    assert events[0][2]["translation"] == [0.1, 0.2, 0.3]
