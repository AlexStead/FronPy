"""
Recording and running FronPy sessions as Python code, for the GUI (kept free of Tk so that
it can be used and tested without a display):

  * SessionLog: the Python code equivalent to what has been done in the GUI (loading
    datasets, adding columns, estimating models, exporting results), which can be saved as
    a script and run again, with Python or with the GUI's File > Run Script.
  * Interpreter: runs scripts and console commands in a namespace shared with the GUI, in
    which `datasets` and `models` are the GUI's dictionaries of datasets and models, so
    that what a script or command creates appears in the GUI and vice versa.
"""
import ast
import codeop
import contextlib
import datetime
import io
import json
import os
import sys
import textwrap
import traceback

import numpy as np


# --- Settings remembered between sessions (e.g. the working directory) ---

def settings_path():
    """
    The file holding the GUI's settings: FronPy/settings.json in the user's application data
    folder (%APPDATA% on Windows, $XDG_CONFIG_HOME or ~/.config elsewhere), or the file named
    by the environment variable FRONPY_SETTINGS, if it is set.
    """
    override = os.environ.get("FRONPY_SETTINGS")
    if override:
        return override
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "FronPy", "settings.json")


def load_settings():
    """The saved settings, as a dict (empty if there are none or the file cannot be read)."""
    try:
        with open(settings_path(), encoding="utf-8") as f:
            settings = json.load(f)
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    """Save the settings (a dict). Returns True if they were saved."""
    path = settings_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
        return True
    except OSError:
        return False


def script_path(path, directory=None):
    """
    A path as it should appear in a recorded script: relative to the working directory
    (`directory`, by default the current one), with forward slashes, if the file is inside
    it, so that the script still runs when the folder is moved or shared; otherwise absolute.
    """
    directory = os.path.abspath(directory or os.getcwd())
    full = os.path.abspath(path)
    try:
        relative = os.path.relpath(full, directory)
    except ValueError:                      # e.g. on another drive (Windows)
        return full
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return full
    return relative.replace(os.sep, "/")


def py_value(value):
    """Python source for a value used in recorded code (numbers exactly, arrays as np.array)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return repr(None if value is None else bool(value))
    if isinstance(value, (int, np.integer)):
        return repr(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))            # repr gives the shortest string that reads back exactly
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, np.ndarray):
        return "np.array([" + ", ".join(py_value(v) for v in value.ravel().tolist()) + "])"
    if isinstance(value, (list, tuple)):
        items = ", ".join(py_value(v) for v in value)
        return f"[{items}]" if isinstance(value, list) else f"({items}{',' if len(value) == 1 else ''})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{py_value(k)}: {py_value(v)}" for k, v in value.items()) + "}"
    return repr(value)


def format_call(target, function, args=(), kwargs=None, width=100):
    """
    Source for `target = function(args..., key=value, ...)`, one argument per line when it
    does not fit on one line (long values, e.g. starting values, are wrapped).
    """
    parts = list(args) + [f"{k}={py_value(v)}" for k, v in (kwargs or {}).items()]
    prefix = f"{target} = " if target else ""
    one_line = f"{prefix}{function}({', '.join(parts)})"
    if len(one_line) <= width:
        return one_line
    lines = [f"{prefix}{function}("]
    for part in parts:
        wrapped = textwrap.wrap(part, width=width - 4, subsequent_indent="    ", break_long_words=False,
                                break_on_hyphens=False) or [part]
        lines += ["    " + w for w in wrapped[:-1]] + ["    " + wrapped[-1] + ","]
    return "\n".join(lines) + "\n)"


class SessionLog:
    """
    The Python code equivalent to a GUI session, as a list of blocks (each a string of one or
    more lines, optionally preceded by comment lines). Listeners, called with no arguments
    after each change, let a window show the log as it grows.
    """

    def __init__(self, version=""):
        self.version = version
        self.started = datetime.datetime.now()
        self.start_directory = os.getcwd()   # the working directory at the start of the script
        self.blocks = []
        self.listeners = []

    def record(self, code, comment=None):
        """Add a block of code, with an optional comment (one or more lines) above it."""
        lines = [f"# {line}" if line else "#" for line in comment.splitlines()] if comment else []
        self.blocks.append("\n".join(lines + [code.rstrip("\n")]))
        self._changed()

    def note(self, comment):
        """Add a comment only (for actions with no code, e.g. a plot shown on screen)."""
        self.blocks.append("\n".join(f"# {line}" if line else "#" for line in comment.splitlines()))
        self._changed()

    def clear(self):
        self.blocks = []
        self.started = datetime.datetime.now()
        self.start_directory = os.getcwd()
        self._changed()

    def change_directory(self, directory):
        """
        Record a change of working directory: before anything else has been recorded, it
        becomes the script's starting directory; after, an os.chdir() line is recorded.
        """
        if self.blocks:
            self.record(f"os.chdir({directory!r})", comment="Working directory")
        else:
            self.start_directory = directory
            self._changed()

    def _changed(self):
        for listener in list(self.listeners):
            listener()

    def header(self):
        version = f" (FronPy {self.version})" if self.version else ""
        return "\n".join([
            f"# FronPy session script, recorded by the FronPy GUI{version}, "
            f"session started {self.started:%Y-%m-%d %H:%M}.",
            "# Run it with Python, or in the FronPy GUI with File > Run Script.",
            "import os",
            "import numpy as np",
            "import pandas as pd",
            "import fronpy",
            "",
            "# The working directory: files below are relative to it. To run the script elsewhere,",
            "# e.g. after moving the project folder, change this line.",
            f"os.chdir({self.start_directory!r})",
            "",
            "datasets = {}   # loaded datasets, by name",
            "models = {}     # estimated models, by name",
        ])

    def script(self):
        """The whole session as a Python script."""
        return self.header() + "\n\n" + "\n\n".join(self.blocks) + ("\n" if self.blocks else "")


def is_inspection(source):
    """
    True if `source` is a single bare name, attribute or subscript (e.g. `models` or
    `models['m1'].theta`), i.e. a command that only looks at something, which need not be
    recorded in the session log.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return False
    node = tree.body[0].value
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return isinstance(node, ast.Name)


class Interpreter:
    """
    Runs Python code (console commands or whole scripts) in a persistent namespace,
    capturing what it prints and any error. The namespace is a dict supplied by the caller,
    e.g. one holding the GUI's `datasets` and `models` dictionaries.
    """

    def __init__(self, namespace):
        self.namespace = namespace
        self.history = []

    @staticmethod
    def is_complete(source):
        """False if `source` is an incomplete statement (e.g. the first line of a for loop),
        True if it is complete or has a syntax error (which running it will report)."""
        try:
            return codeop.compile_command(source, "<console>", "single") is not None
        except (SyntaxError, ValueError, OverflowError):
            return True

    def run(self, source, filename="<console>"):
        """
        Run `source`. A single statement is run as at an interactive prompt (the value of an
        expression is printed); several statements, or a script, are run in turn.
        Returns (output, ok): everything printed, including any traceback, and whether it ran
        without an error.
        """
        if filename == "<console>" and source.strip():
            self.history.append(source)
        buffer = io.StringIO()
        ok = True
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            try:
                try:
                    code = compile(source, filename, "single" if filename == "<console>" else "exec")
                except SyntaxError:
                    if filename != "<console>":
                        raise
                    code = compile(source, filename, "exec")     # several statements
                exec(code, self.namespace)
            except SystemExit as e:                               # e.g. sys.exit() in a script
                if e.code not in (None, 0):
                    ok = False
                    print(f"The script exited with status {e.code}.")
            except BaseException as e:                            # report it, as Python would
                ok = False
                tb = e.__traceback__
                if tb is not None and tb.tb_frame.f_code is Interpreter.run.__code__:
                    tb = tb.tb_next                               # hide this function's own frame
                print("".join(traceback.format_exception(type(e), e, tb)), end="")
        return buffer.getvalue(), ok
