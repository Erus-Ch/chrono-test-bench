import os
import time
import unittest


@unittest.skipUnless(os.environ.get("CHRONO_GUI_TEST") == "1", "Requires a desktop session")
class NativeWindowTests(unittest.TestCase):
    def test_cyclic_beam_window_worker_and_replay(self):
        import sys
        import tkinter as tk

        from chrono_test_bench.workbench import Workbench

        root = tk.Tk()
        self.addCleanup(root.destroy)
        if sys.platform == "darwin":
            self.assertEqual(root.tk.call("tk", "windowingsystem"), "aqua")
        app = Workbench(root)
        app.alert = lambda title, error: self.fail(f"{title}: {error}")
        app.open_cycle_example()
        root.update()
        self.assertTrue(app.tree.exists("repeat"))
        app.edit_program()
        root.update()
        editor = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
        self.assertEqual(editor.title(), "Load Program")
        editor.destroy()
        app.run()
        deadline = time.monotonic()+45
        try:
            while app.process is not None and time.monotonic() < deadline:
                root.update()
                time.sleep(.01)
            self.assertIsNone(app.process)
            self.assertEqual(app.data.status, "Completed", list(app.diagnostics))
            self.assertEqual(len(app.data.stages), 13)
            self.assertIn("Cycle 3/3", app.program_position.cget("text"))
            app.seek(0)
            root.update()
            self.assertIn("Step 1", app.program_position.cget("text"))
            self.assertIsNotNone(app.plot.background)
        finally:
            if app.process is not None:
                app.process.terminate()
                app.process.wait(timeout=5)
