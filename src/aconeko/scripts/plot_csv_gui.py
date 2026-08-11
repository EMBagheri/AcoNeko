#!/usr/bin/env python3
"""
XY plotter for CSV files with a GUI and JSON state files.
"""

import ast
import csv
import json
import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox, simpledialog

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.ticker import (
    FuncFormatter, LogFormatter, LogFormatterSciNotation, LogLocator,
    NullFormatter, NullLocator, ScalarFormatter,
)
import numpy as np

plt.rc('font', family='serif')
plt.rcParams['mathtext.fontset'] = 'cm'
mpl.rcParams['axes.formatter.use_mathtext'] = True
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42


PLOT_STATE_SCHEMA = "aconeko.plot_csv.state"
PLOT_STATE_VERSION = 1
FIGURE_FILE_TYPES = (
    ("PNG", "*.png"),
    ("PDF", "*.pdf"),
    ("SVG", "*.svg"),
    ("EPS", "*.eps"),
)
FIGURE_EXTENSIONS = tuple(
    pattern.removeprefix("*") for _, pattern in FIGURE_FILE_TYPES
)


def ensure_filename_extension(path, default_extension, allowed_extensions):
    """
    Appends default_extension if path ends in none of allowed_extensions.
    """

    if not path:
        return path
    extensions = tuple(ext.lower() for ext in allowed_extensions)
    if path.lower().endswith(extensions):
        return path
    return path + default_extension


def figure_extension_from_dialog(selected_type):
    """
    Returns the extension of the file type chosen in the save dialog, .png by default.
    """

    selected = (selected_type or "").lower()
    for label, pattern in FIGURE_FILE_TYPES:
        extension = pattern.removeprefix("*")
        if label.lower() in selected or extension in selected:
            return extension
    return ".png"

_NUMPY_FUNCTIONS = {
    "abs": np.abs,
    "arccos": np.arccos,
    "arcsin": np.arcsin,
    "arctan": np.arctan,
    "ceil": np.ceil,
    "clip": np.clip,
    "cos": np.cos,
    "exp": np.exp,
    "floor": np.floor,
    "log": np.log,
    "log10": np.log10,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "sin": np.sin,
    "sqrt": np.sqrt,
    "tan": np.tan,
    "where": np.where,
}
_BINARY_OPERATORS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.FloorDiv: np.floor_divide,
    ast.Mod: np.mod,
    ast.Pow: np.power,
    ast.BitAnd: np.logical_and,
    ast.BitOr: np.logical_or,
}
_COMPARISON_OPERATORS = {
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
}


class UnsafeCalculatorExpression(ValueError):
    """
    Raised for a calculator expression the evaluator does not accept.
    """


def _parse_calculator_expression(expression):
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeCalculatorExpression("calculator expression must be nonempty text")
    if len(expression) > 1000:
        raise UnsafeCalculatorExpression("calculator expression exceeds 1000 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeCalculatorExpression(
            f"invalid calculator syntax at column {exc.offset}: {exc.msg}"
        ) from exc
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise UnsafeCalculatorExpression("calculator expression is too complex")
    _validate_calculator_node(tree)
    return tree


def _validate_calculator_node(node):
    """
    Checks that each node is a number, a name, np.e, np.pi, an operator or an np function.
    """

    if isinstance(node, ast.Expression):
        _validate_calculator_node(node.body)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeCalculatorExpression(
                "only finite numeric constants are allowed"
            )
        try:
            finite = np.isfinite(float(node.value))
        except OverflowError as exc:
            raise UnsafeCalculatorExpression(
                "only finite numeric constants are allowed"
            ) from exc
        if not finite:
            raise UnsafeCalculatorExpression(
                "only finite numeric constants are allowed"
            )
        return
    if isinstance(node, ast.Name):
        if node.id == "np" or node.id.startswith("_"):
            raise UnsafeCalculatorExpression(
                f"reserved calculator name '{node.id}'"
            )
        return
    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "np"
            and node.attr in {"e", "pi"}
        ):
            return
        raise UnsafeCalculatorExpression(
            "attribute access is forbidden in calculator expressions"
        )
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub, ast.Not)
    ):
        _validate_calculator_node(node.operand)
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        _validate_calculator_node(node.left)
        _validate_calculator_node(node.right)
        return
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        if type(node.ops[0]) in _COMPARISON_OPERATORS:
            _validate_calculator_node(node.left)
            _validate_calculator_node(node.comparators[0])
            return
    if isinstance(node, ast.Call):
        function = node.func
        if not (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == "np"
            and function.attr in _NUMPY_FUNCTIONS
        ):
            raise UnsafeCalculatorExpression(
                "only documented np arithmetic functions are allowed"
            )
        if any(keyword.arg is None for keyword in node.keywords):
            raise UnsafeCalculatorExpression(
                "expanded keyword arguments are forbidden"
            )
        for argument in node.args:
            _validate_calculator_node(argument)
        for keyword in node.keywords:
            _validate_calculator_node(keyword.value)
        return
    raise UnsafeCalculatorExpression(
        f"forbidden calculator syntax: {type(node).__name__}"
    )


def evaluate_calculator_expression(expression, arrays):
    """
    Evaluates an expression of the CSV columns elementwise with numpy.
    """

    tree = _parse_calculator_expression(expression)
    numeric_arrays = {
        name: np.asarray(value, dtype=float) for name, value in arrays.items()
    }

    def interpret(node):
        if isinstance(node, ast.Expression):
            return interpret(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(
                node.value, (int, float)
            ):
                raise UnsafeCalculatorExpression(
                    "only finite numeric constants are allowed"
                )
            value = float(node.value)
            if not np.isfinite(value):
                raise UnsafeCalculatorExpression(
                    "only finite numeric constants are allowed"
                )
            return value
        if isinstance(node, ast.Name):
            if node.id not in numeric_arrays:
                raise UnsafeCalculatorExpression(
                    f"unknown numeric array '{node.id}'"
                )
            return numeric_arrays[node.id]
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "np"
                and node.attr in {"e", "pi"}
            ):
                return getattr(np, node.attr)
            raise UnsafeCalculatorExpression(
                "attribute access is forbidden in calculator expressions"
            )
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub, ast.Not)
        ):
            operand = interpret(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return np.negative(operand)
            return np.logical_not(operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = interpret(node.left)
            right = interpret(node.right)
            if isinstance(node.op, ast.Pow) and np.ndim(right) == 0:
                if abs(float(right)) > 1000.0:
                    raise UnsafeCalculatorExpression(
                        "calculator exponent magnitude must not exceed 1000"
                    )
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            operator = type(node.ops[0])
            if operator in _COMPARISON_OPERATORS:
                return _COMPARISON_OPERATORS[operator](
                    interpret(node.left), interpret(node.comparators[0])
                )
        if isinstance(node, ast.Call):
            function = node.func
            if not (
                isinstance(function, ast.Attribute)
                and isinstance(function.value, ast.Name)
                and function.value.id == "np"
                and function.attr in _NUMPY_FUNCTIONS
            ):
                raise UnsafeCalculatorExpression(
                    "only documented np arithmetic functions are allowed"
                )
            if any(keyword.arg is None for keyword in node.keywords):
                raise UnsafeCalculatorExpression(
                    "expanded keyword arguments are forbidden"
                )
            return _NUMPY_FUNCTIONS[function.attr](
                *(interpret(argument) for argument in node.args),
                **{
                    keyword.arg: interpret(keyword.value)
                    for keyword in node.keywords
                },
            )
        raise UnsafeCalculatorExpression(
            f"forbidden calculator syntax: {type(node).__name__}"
        )

    with np.errstate(all="raise"):
        try:
            result = np.asarray(interpret(tree), dtype=float)
        except UnsafeCalculatorExpression:
            raise
        except (FloatingPointError, TypeError, ValueError) as exc:
            raise UnsafeCalculatorExpression(str(exc)) from exc
    if not np.all(np.isfinite(result)):
        raise UnsafeCalculatorExpression("calculator result contains non-finite values")
    return result


def _reject_unknown_keys(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f"{label} contains unknown key(s): {unknown}")


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    try:
        finite = np.isfinite(float(value))
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not finite:
        raise ValueError(f"{label} must be a finite number")


def normalize_scale_name(scale_name):
    """
    Maps log to log10.
    """

    scale_name = (scale_name or "").lower()
    return "log10" if scale_name == "log" else scale_name


def validate_tick_format(format_string, label="tick format"):
    """
    Accepts a blank format, scientific or a printf format such as %.2f.
    """

    if not isinstance(format_string, str):
        raise ValueError(f"{label} must be text")
    format_string = format_string.strip()
    if not format_string or format_string.lower() == "scientific":
        return format_string
    if len(format_string) > 64 or not format_string.startswith("%"):
        raise ValueError(
            f"{label} must be blank, 'scientific', or a printf format such as %.2f"
        )
    try:
        format_string % 0.0
    except (TypeError, ValueError):
        try:
            format_string % 0
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {label}: {format_string!r}") from exc
    return format_string


def make_safe_str_formatter(format_string):
    """
    Tick formatter for a printf format, None for a blank one.
    """

    format_string = validate_tick_format(format_string)
    if not format_string:
        return None
    if format_string.lower() == "scientific":
        raise ValueError("scientific formatting requires ScalarFormatter")

    def render(value, _position=None):
        try:
            if any(token in format_string for token in ("%d", "%i")):
                return format_string % int(round(value))
            return format_string % float(value)
        except (TypeError, ValueError, OverflowError):
            return f"{value:g}"

    return FuncFormatter(render)


def style_axis_text(axis, font_size, font_weight, family, color):
    """
    Sets font size, weight, family and color of the tick labels and the offset text.
    """

    for label in axis.get_ticklabels():
        label.set_fontsize(font_size)
        label.set_fontweight(font_weight)
        label.set_family(family)
        label.set_color(color)
    offset = axis.get_offset_text()
    offset.set_fontsize(font_size)
    offset.set_fontweight(font_weight)
    offset.set_family(family)
    offset.set_color(color)


def apply_axis_scale(
    axes, which, scale_name, *, log_tick_style="plain", minor_ticks=True
):
    """
    Sets a linear, log10 or log2 axis with its tick locators and formatters.
    """

    scale_name = normalize_scale_name(scale_name)
    axis = getattr(axes, f"{which}axis")
    setter = getattr(axes, f"set_{which}scale")
    if scale_name == "linear":
        setter("linear")
        axis.set_major_locator(mpl.ticker.AutoLocator())
        axis.set_minor_locator(
            mpl.ticker.AutoMinorLocator() if minor_ticks else NullLocator()
        )
        axis.set_major_formatter(ScalarFormatter(useMathText=True))
        axis.set_minor_formatter(NullFormatter())
        return
    base = 2.0 if scale_name == "log2" else 10.0
    setter("log", base=base)
    axis.set_major_locator(LogLocator(base=base))
    if log_tick_style == "scientific":
        axis.set_major_formatter(LogFormatterSciNotation(base=base, labelOnlyBase=True))
    else:
        axis.set_major_formatter(LogFormatter(base=base, labelOnlyBase=True))
    axis.set_minor_locator(
        LogLocator(base=base, subs="auto") if minor_ticks else NullLocator()
    )
    axis.set_minor_formatter(NullFormatter())


def apply_tick_format(axes, which, format_string, scale_name):
    """
    Sets the tick format of one axis, scientific only on a linear axis.
    """

    format_string = validate_tick_format(format_string)
    if not format_string:
        return
    axis = getattr(axes, f"{which}axis")
    if format_string.lower() == "scientific":
        if normalize_scale_name(scale_name) != "linear":
            return
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0))
    else:
        formatter = make_safe_str_formatter(format_string)
    axis.set_major_formatter(formatter)
    axis.set_minor_formatter(NullFormatter())


def _unique_sorted(values):

    return sorted({value for value in values if np.isfinite(value)})


_TOP_STATE_DEFAULTS = {
    "show_legend": True,
    "tick_font_size": "",
    "figure_width_inches": 6.4,
    "figure_height_inches": 4.8,
    "legend_frameon": True,
    "legend_framealpha": 0.8,
    "legend_edgecolor": "0.8",
    "tick_direction": "out",
    "tick_top": False,
    "tick_right": False,
    "x_log_tick_style": "plain",
    "y_log_tick_style": "plain",
    "x_minor_ticks": True,
    "y_minor_ticks": True,
    "save_bbox_inches": "none",
    "print_every_value_x": False,
    "print_every_value_y": False,
    "show_begin_end_x": False,
    "show_begin_end_y": False,
    "x_tick_format": "",
    "y_tick_format": "",
    "y2_tick_format": "",
    "subplot_left": 0.125,
    "subplot_right": 0.9,
    "subplot_top": 0.88,
    "subplot_bottom": 0.11,
    "subplot_wspace": 0.2,
    "subplot_hspace": 0.2,
    "x_label_pad": 4.0,
    "y_label_pad": 4.0,
    "y2_label_pad": 4.0,
}
_FRAME_STATE_DEFAULTS = {"alpha": 1.0, "x_format": "", "y_format": ""}


def validate_plot_state(state):
    """
    Checks the keys, types and ranges of a plot state and fills the defaults.
    """

    top_keys = {
        "schema", "version", "csv_frames", "x_limits", "y_limits",
        "y2_limits", "x_label", "y_label", "y2_label", "fig_title",
        "x_scale_option", "y_scale_option", "y2_scale_option",
        "font_option", "font_size", "legend_font_size", "legend_location",
        "legend2_location", "bold", "text_color", "axis_thickness",
        "tick_thickness", "tick_length", "enable_right_axis", "dpi",
        *_TOP_STATE_DEFAULTS,
    }
    _reject_unknown_keys(state, top_keys, "plot state")
    if state.get("schema") != PLOT_STATE_SCHEMA:
        raise ValueError(f"plot state schema must be '{PLOT_STATE_SCHEMA}'")
    if (
        isinstance(state.get("version"), bool)
        or state.get("version") != PLOT_STATE_VERSION
    ):
        raise ValueError(
            f"unsupported plot state version {state.get('version')!r}, "
            f"expected {PLOT_STATE_VERSION}"
        )

    normalized = dict(state)
    for key, default in _TOP_STATE_DEFAULTS.items():
        normalized.setdefault(key, default)
    frames = normalized.get("csv_frames")
    if not isinstance(frames, list):
        raise ValueError("plot state csv_frames must be a JSON list")
    frame_keys = {
        "file_path", "x_column", "y_column", "x_scale_factor",
        "y_scale_factor", "x_offset", "y_offset", "legend", "line_color",
        "line_width", "marker_type", "marker_size", "line_style",
        "use_right_axis", "calculators", *_FRAME_STATE_DEFAULTS,
    }
    required_frame_keys = frame_keys - set(_FRAME_STATE_DEFAULTS)
    string_frame_keys = {
        "file_path", "x_column", "y_column", "legend", "line_color",
        "marker_type", "line_style", "x_format", "y_format",
    }
    numeric_frame_keys = {
        "x_scale_factor", "y_scale_factor", "x_offset", "y_offset",
        "line_width", "marker_size", "alpha",
    }
    # Check each CSV panel and its calculators
    normalized_frames = []
    for index, original_frame in enumerate(frames):
        label = f"plot state csv_frames[{index}]"
        _reject_unknown_keys(original_frame, frame_keys, label)
        frame = dict(original_frame)
        for key, default in _FRAME_STATE_DEFAULTS.items():
            frame.setdefault(key, default)
        missing = sorted(required_frame_keys - set(frame))
        if missing:
            raise ValueError(f"{label} is missing key(s): {missing}")
        for key in string_frame_keys:
            if not isinstance(frame[key], str):
                raise ValueError(f"{label}.{key} must be text")
        validate_tick_format(frame["x_format"], f"{label}.x_format")
        validate_tick_format(frame["y_format"], f"{label}.y_format")
        for key in numeric_frame_keys:
            _finite_number(frame[key], f"{label}.{key}")
        if not 0.0 <= float(frame["alpha"]) <= 1.0:
            raise ValueError(f"{label}.alpha must be between 0 and 1")
        if not isinstance(frame["use_right_axis"], bool):
            raise ValueError(f"{label}.use_right_axis must be boolean")
        calculators = frame["calculators"]
        if not isinstance(calculators, list):
            raise ValueError(f"{label}.calculators must be a JSON list")
        for calc_index, calculator in enumerate(calculators):
            calc_label = f"{label}.calculators[{calc_index}]"
            _reject_unknown_keys(calculator, {"name", "expression"}, calc_label)
            if set(calculator) != {"name", "expression"}:
                raise ValueError(f"{calc_label} requires name and expression")
            if not isinstance(calculator["name"], str) or not calculator["name"].strip():
                raise ValueError(f"{calc_label}.name must be nonempty text")
            _parse_calculator_expression(calculator["expression"])
        normalized_frames.append(frame)
    normalized["csv_frames"] = normalized_frames

    for key in (
        "x_limits", "y_limits", "y2_limits", "x_label", "y_label",
        "y2_label", "fig_title", "x_scale_option", "y_scale_option",
        "y2_scale_option", "font_option", "font_size", "legend_font_size",
        "tick_font_size", "legend_location", "legend2_location", "text_color",
        "legend_edgecolor", "tick_direction", "x_log_tick_style",
        "y_log_tick_style", "save_bbox_inches",
        "x_tick_format", "y_tick_format", "y2_tick_format",
    ):
        if not isinstance(normalized.get(key), str):
            raise ValueError(f"plot state {key} must be text")
    for key in ("x_tick_format", "y_tick_format", "y2_tick_format"):
        validate_tick_format(normalized[key], f"plot state {key}")
    for key in (
        "bold", "enable_right_axis", "show_legend", "legend_frameon",
        "tick_top", "tick_right", "x_minor_ticks", "y_minor_ticks",
        "print_every_value_x",
        "print_every_value_y", "show_begin_end_x", "show_begin_end_y",
    ):
        if not isinstance(normalized.get(key), bool):
            raise ValueError(f"plot state {key} must be boolean")
    for key in (
        "axis_thickness", "tick_thickness", "tick_length", "dpi",
        "figure_width_inches", "figure_height_inches", "legend_framealpha",
        "subplot_left", "subplot_right", "subplot_top", "subplot_bottom",
        "subplot_wspace", "subplot_hspace",
        "x_label_pad", "y_label_pad", "y2_label_pad",
    ):
        _finite_number(normalized.get(key), f"plot state {key}")
    if int(normalized["dpi"]) != normalized["dpi"] or int(normalized["dpi"]) <= 0:
        raise ValueError("plot state dpi must be a positive integer")
    for key in ("figure_width_inches", "figure_height_inches"):
        if float(normalized[key]) <= 0.0:
            raise ValueError(f"plot state {key} must be positive")
    if not 0.0 <= float(normalized["legend_framealpha"]) <= 1.0:
        raise ValueError("plot state legend_framealpha must be between 0 and 1")
    if normalized["tick_direction"] not in {"in", "out", "inout"}:
        raise ValueError("plot state tick_direction must be in, out, or inout")
    for key in ("x_log_tick_style", "y_log_tick_style"):
        if normalized[key] not in {"plain", "scientific"}:
            raise ValueError(f"plot state {key} must be plain or scientific")
    if normalized["save_bbox_inches"] not in {"none", "tight"}:
        raise ValueError("plot state save_bbox_inches must be none or tight")
    if normalized["tick_font_size"].strip():
        try:
            tick_font_size = float(normalized["tick_font_size"])
        except ValueError as exc:
            raise ValueError("plot state tick_font_size must be numeric text") from exc
        if not np.isfinite(tick_font_size) or tick_font_size <= 0.0:
            raise ValueError("plot state tick_font_size must be positive")
    for key in ("x_scale_option", "y_scale_option", "y2_scale_option"):
        normalized[key] = normalize_scale_name(normalized[key])
        if normalized[key] not in {"linear", "log10", "log2"}:
            raise ValueError(f"plot state {key} must be linear, log10, or log2")
    left, right = float(normalized["subplot_left"]), float(normalized["subplot_right"])
    bottom, top = float(normalized["subplot_bottom"]), float(normalized["subplot_top"])
    if not (0.0 <= left < right <= 1.0):
        raise ValueError("subplot margins require 0 <= left < right <= 1")
    if not (0.0 <= bottom < top <= 1.0):
        raise ValueError("subplot margins require 0 <= bottom < top <= 1")
    return normalized


def _read_json_object(path, label):
    """
    Reads a JSON file that holds one object.
    """

    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _normalize_legacy_plot_state(payload):
    """
    Adds schema and version to a state that has csv_frames but neither key.
    """

    has_schema = "schema" in payload
    has_version = "version" in payload
    if not has_schema and not has_version and "csv_frames" in payload:
        payload = dict(payload)
        payload["schema"] = PLOT_STATE_SCHEMA
        payload["version"] = PLOT_STATE_VERSION
    return payload


def load_plot_state(path):
    """
    Reads and checks a plot state file.
    """

    payload = _read_json_object(path, "selected JSON")
    payload = _normalize_legacy_plot_state(payload)
    return validate_plot_state(payload)


def load_csv_data(file_path):
    """
    Loads CSV data from file_path using the csv module.
    Returns a tuple: (data, headers)
      - data is a dict mapping each header to a list of values (as strings or numbers)
      - headers is a list of header names.
    """
    with open(file_path, newline='') as csvfile:
        reader = csv.reader(csvfile)
        headers = next(reader)
        data = {h: [] for h in headers}
        for row in reader:
            for h, v in zip(headers, row):
                try:
                    data[h].append(float(v))
                except ValueError:
                    data[h].append(v)
    return data, headers


class CalculatorFrame(tk.Frame):
    """
    A frame to define a new array via elementwise expression.
    """
    def __init__(self, master, csv_frame, name="", expression="", *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.csv_frame = csv_frame
        self.name_var = tk.StringVar(value=name)
        self.expr_var = tk.StringVar(value=expression)
        self.original_name = name

        tk.Label(self, text="New Array Name:").grid(row=0, column=0)
        tk.Entry(self, textvariable=self.name_var).grid(row=0, column=1)
        tk.Label(self, text="Expression:").grid(row=1, column=0)
        tk.Entry(self, textvariable=self.expr_var).grid(row=1, column=1)

        tk.Label(self, text="Available Arrays:").grid(row=0, column=2, padx=(20,0))
        self.listbox = tk.Listbox(self, height=6)
        self._populate_listbox()
        self.listbox.grid(row=1, column=2, rowspan=2, padx=(20,0))
        self.listbox.bind('<KeyRelease>', self._on_key_press)
        self.listbox.bind('<Double-Button-1>', self._on_double_click)

        tk.Button(self, text="Apply", command=self.apply_calc).grid(row=3, column=0)
        tk.Button(self, text="Remove", command=self.remove_calc).grid(row=3, column=1)

    def _populate_listbox(self):
        self.listbox.delete(0, tk.END)
        for h in sorted(self.csv_frame.headers, key=str.lower):
            self.listbox.insert(tk.END, h)

    def _on_key_press(self, event):
        key = event.char.upper()
        if not key.isalpha():
            return
        for i, item in enumerate(self.listbox.get(0, tk.END)):
            if item.upper().startswith(key):
                self.listbox.selection_clear(0, tk.END)
                self.listbox.selection_set(i)
                self.listbox.see(i)
                break

    def _on_double_click(self, event):
        sel = self.listbox.curselection()
        if not sel:
            return
        name = self.listbox.get(sel[0])
        current = self.expr_var.get()
        self.expr_var.set((current + ' ' + name).strip())

    def get_state(self):
        return {'name': self.name_var.get(), 'expression': self.expr_var.get()}

    def apply_calc(self):
        name = self.name_var.get().strip()
        expr = self.expr_var.get().strip()
        if not name or not expr:
            messagebox.showerror("Error", "Please enter both name and expression.")
            return
        is_update = (self.original_name and self.original_name == name)
        if name in self.csv_frame.headers and not is_update:
            messagebox.showerror("Error", f"Array '{name}' already exists.")
            return
        # Numeric columns of the CSV file
        arrs = {}
        for h in self.csv_frame.headers:
            try:
                arrs[h] = np.array(self.csv_frame.csv_data[h], dtype=float)
            except Exception:
                pass
        try:
            result = evaluate_calculator_expression(expr, arrs)
            row_counts = {array.size for array in arrs.values()}
            if len(row_counts) != 1:
                raise ValueError("CSV numeric columns have inconsistent lengths")
            row_count = row_counts.pop()
            # Constant result for every row
            if result.ndim == 0:
                result = np.full(row_count, float(result), dtype=float)
            else:
                result = np.asarray(result, dtype=float).reshape(-1)
            if result.size != row_count:
                raise ValueError(
                    f"calculator produced {result.size} values for {row_count} rows"
                )
        except Exception as e:
            messagebox.showerror("Error", f"Invalid expression:\n{e}")
            return
        # Add or update the new column
        res_list = result.tolist()
        self.csv_frame.csv_data[name] = res_list
        if not is_update:
            self.csv_frame.headers.append(name)
            self.original_name = name
        self.csv_frame.headers.sort(key=str.lower)
        self.csv_frame.x_combobox['values'] = self.csv_frame.headers
        self.csv_frame.y_combobox['values'] = self.csv_frame.headers
        self._populate_listbox()
        messagebox.showinfo("Applied",
                            f"Array '{name}' {'updated' if is_update else 'added'}.")

    def remove_calc(self):
        self.destroy()
        if self in self.csv_frame.calculators:
            self.csv_frame.calculators.remove(self)


class CSVFrame(tk.Frame):
    """
    One panel per CSV file.
    """
    def __init__(self, master, csv_data, headers, file_path, parent, *args, **kwargs):
        super().__init__(master, *args, **kwargs)
        self.csv_data = csv_data
        self.headers = sorted(headers, key=str.lower)
        self.file_path = file_path
        self.parent = parent
        self.calculators = []

        # column selections and transforms
        self.x_column = tk.StringVar(value=self.headers[0])
        self.y_column = tk.StringVar(
            value=self.headers[1] if len(self.headers) > 1 else self.headers[0]
        )
        self.x_scale_factor = tk.DoubleVar(value=1.0)
        self.y_scale_factor = tk.DoubleVar(value=1.0)
        self.x_offset = tk.DoubleVar(value=0.0)
        self.y_offset = tk.DoubleVar(value=0.0)

        # plot style
        self.legend = tk.StringVar(value="CSV Plot")
        self.line_color = tk.StringVar(value="#000000")
        self.line_width = tk.DoubleVar(value=1.0)
        self.marker_type = tk.StringVar(value='None')
        self.marker_size = tk.DoubleVar(value=5.0)
        self.line_style = tk.StringVar(value='-')
        self.use_right_axis = tk.BooleanVar(value=False)
        self.alpha = tk.DoubleVar(value=1.0)
        self.x_format = tk.StringVar(value="")
        self.y_format = tk.StringVar(value="")

        tk.Label(self, text=f"CSV File: {file_path}",
                 font=('Arial', 10, 'bold')).grid(
            row=0, column=0, columnspan=4, pady=(5, 10)
        )
        tk.Label(self, text="X Column:").grid(row=1, column=0)
        self.x_combobox = ttk.Combobox(
            self, textvariable=self.x_column, values=self.headers,
            state="readonly"
        )
        self.x_combobox.grid(row=1, column=1)
        self.x_combobox.bind(
            '<KeyRelease>',
            lambda e: self._on_combo_key(e, self.x_combobox)
        )
        tk.Label(self, text="Y Column:").grid(row=1, column=2)
        self.y_combobox = ttk.Combobox(
            self, textvariable=self.y_column, values=self.headers,
            state="readonly"
        )
        self.y_combobox.grid(row=1, column=3)
        self.y_combobox.bind(
            '<KeyRelease>',
            lambda e: self._on_combo_key(e, self.y_combobox)
        )

        tk.Label(self, text="X Scale:").grid(row=2, column=0)
        tk.Entry(self, textvariable=self.x_scale_factor).grid(
            row=2, column=1
        )
        tk.Label(self, text="Y Scale:").grid(row=2, column=2)
        tk.Entry(self, textvariable=self.y_scale_factor).grid(
            row=2, column=3
        )
        tk.Label(self, text="X Offset:").grid(row=3, column=0)
        tk.Entry(self, textvariable=self.x_offset).grid(row=3, column=1)
        tk.Label(self, text="Y Offset:").grid(row=3, column=2)
        tk.Entry(self, textvariable=self.y_offset).grid(row=3, column=3)

        tk.Label(self, text="Legend:").grid(row=4, column=0)
        tk.Entry(self, textvariable=self.legend).grid(row=4, column=1)
        tk.Label(self, text="Line Color:").grid(row=4, column=2)
        tk.Button(self, text="Choose Color",
                  command=self.choose_color).grid(row=4, column=3)
        tk.Label(self, text="Line Width:").grid(row=5, column=0)
        tk.Entry(self, textvariable=self.line_width).grid(row=5, column=1)
        tk.Label(self, text="Marker Type:").grid(row=5, column=2)
        tk.OptionMenu(self, self.marker_type,
                      'None', 'o', 's', '*', '+', 'x', 'D', '|').grid(
            row=5, column=3
        )
        tk.Label(self, text="Marker Size:").grid(row=6, column=0)
        tk.Entry(self, textvariable=self.marker_size).grid(
            row=6, column=1
        )
        tk.Label(self, text="Line Style:").grid(row=6, column=2)
        tk.OptionMenu(self, self.line_style,
                      '-', '--', '-.', ':', 'None').grid(
            row=6, column=3
        )
        tk.Checkbutton(self, text="Right Axis",
                       variable=self.use_right_axis).grid(
            row=7, column=0, columnspan=2, sticky='w', pady=(5, 0)
        )
        tk.Label(self, text="Alpha:").grid(row=7, column=2)
        tk.Entry(self, textvariable=self.alpha).grid(row=7, column=3)
        tk.Label(self, text="X Tick Format:").grid(row=8, column=0)
        tk.Entry(self, textvariable=self.x_format).grid(row=8, column=1)
        tk.Label(self, text="Y Tick Format:").grid(row=8, column=2)
        tk.Entry(self, textvariable=self.y_format).grid(row=8, column=3)

        self.calc_container = tk.Frame(self)
        self.calc_container.grid(
            row=0, column=4, rowspan=9, padx=10, pady=5
        )
        tk.Button(self, text="Add Calculator",
                  command=self.add_calculator).grid(row=9, column=4, pady=10)
        tk.Button(self, text="Remove CSV",
                  command=self.remove_csv_file).grid(
            row=10, column=0, columnspan=4, pady=10
        )

    def add_calculator(self, name="", expression=""):
        calc = CalculatorFrame(self.calc_container, self, name, expression)
        calc.pack(fill=tk.X, padx=5, pady=5)
        self.calculators.append(calc)
        return calc

    def _on_combo_key(self, event, combobox):
        key = event.char.upper()
        if not key.isalpha():
            return
        for v in combobox['values']:
            if v.upper().startswith(key):
                combobox.set(v)
                break

    def choose_color(self):
        c = colorchooser.askcolor(title="Choose Line Color")[1]
        if c:
            self.line_color.set(c)

    def remove_csv_file(self):
        self.destroy()
        self.parent.csv_frames.remove(self)
        messagebox.showinfo("Removed", f"{self.file_path} removed")

    def get_state(self):
        return {
            'file_path': self.file_path,
            'x_column': self.x_column.get(), 'y_column': self.y_column.get(),
            'x_scale_factor': self.x_scale_factor.get(), 'y_scale_factor': self.y_scale_factor.get(),
            'x_offset': self.x_offset.get(), 'y_offset': self.y_offset.get(),
            'legend': self.legend.get(), 'line_color': self.line_color.get(),
            'line_width': self.line_width.get(), 'marker_type': self.marker_type.get(),
            'marker_size': self.marker_size.get(), 'line_style': self.line_style.get(),
            'use_right_axis': self.use_right_axis.get(),
            'alpha': self.alpha.get(),
            'x_format': self.x_format.get(),
            'y_format': self.y_format.get(),
            'calculators': [c.get_state() for c in self.calculators]
        }

    def set_state(self, st):
        self.x_column.set(st['x_column'])
        self.y_column.set(st['y_column'])
        self.x_scale_factor.set(st['x_scale_factor'])
        self.y_scale_factor.set(st['y_scale_factor'])
        self.x_offset.set(st['x_offset'])
        self.y_offset.set(st['y_offset'])
        self.legend.set(st['legend'])
        self.line_color.set(st['line_color'])
        self.line_width.set(st['line_width'])
        self.marker_type.set(st['marker_type'])
        self.marker_size.set(st['marker_size'])
        self.line_style.set(st['line_style'])
        self.use_right_axis.set(st.get('use_right_axis', False))
        self.alpha.set(st.get('alpha', 1.0))
        self.x_format.set(st.get('x_format', ''))
        self.y_format.set(st.get('y_format', ''))
        for calc_st in st.get('calculators', []):
            self.add_calculator(calc_st['name'], calc_st['expression'])


class PlotApp:
    def __init__(self, root, *, suppress_windows=False):
        self.root = root
        self.root.title("CSV Plot GUI")
        self.suppress_windows = suppress_windows
        self.csv_frames = []
        self.plot_window = None
        self.ax2 = None
        self._layout_sync_cid = None

        # general settings
        self.x_limits = tk.StringVar(value="")
        self.y_limits = tk.StringVar(value="")
        self.y2_limits = tk.StringVar(value="")
        self.x_label = tk.StringVar(value="")
        self.y_label = tk.StringVar(value="")
        self.y2_label = tk.StringVar(value="")
        self.fig_title = tk.StringVar(value="")
        self.x_scale_option = tk.StringVar(value="linear")
        self.y_scale_option = tk.StringVar(value="linear")
        self.y2_scale_option = tk.StringVar(value="linear")
        self.font_option = tk.StringVar(value="sans-serif")
        self.font_size = tk.StringVar(value="12")
        self.tick_font_size = tk.StringVar(value="")
        self.legend_font_size = tk.StringVar(value="10")
        self.legend_location = tk.StringVar(value="upper left")
        self.show_legend = tk.BooleanVar(value=True)
        self.legend_frameon = tk.BooleanVar(value=True)
        self.legend_framealpha = tk.DoubleVar(value=0.8)
        self.legend_edgecolor = tk.StringVar(value="0.8")
        self.legend2_location = tk.StringVar(value="upper right")
        self.bold = tk.BooleanVar()
        self.text_color = tk.StringVar(value="#000000")
        self.axis_thickness = tk.DoubleVar(value=1.0)
        self.tick_thickness = tk.DoubleVar(value=1.0)
        self.tick_length = tk.DoubleVar(value=5.0)
        self.tick_direction = tk.StringVar(value="out")
        self.tick_top = tk.BooleanVar(value=False)
        self.tick_right = tk.BooleanVar(value=False)
        self.x_log_tick_style = tk.StringVar(value="plain")
        self.y_log_tick_style = tk.StringVar(value="plain")
        self.x_minor_ticks = tk.BooleanVar(value=True)
        self.y_minor_ticks = tk.BooleanVar(value=True)
        self.save_bbox_inches = tk.StringVar(value="none")
        self.figure_width_inches = tk.DoubleVar(value=6.4)
        self.figure_height_inches = tk.DoubleVar(value=4.8)
        self.print_every_value_x = tk.BooleanVar(value=False)
        self.print_every_value_y = tk.BooleanVar(value=False)
        self.show_begin_end_x = tk.BooleanVar(value=False)
        self.show_begin_end_y = tk.BooleanVar(value=False)
        self.x_tick_format = tk.StringVar(value="")
        self.y_tick_format = tk.StringVar(value="")
        self.y2_tick_format = tk.StringVar(value="")
        self.subplot_left = tk.DoubleVar(value=0.125)
        self.subplot_right = tk.DoubleVar(value=0.9)
        self.subplot_top = tk.DoubleVar(value=0.88)
        self.subplot_bottom = tk.DoubleVar(value=0.11)
        self.subplot_wspace = tk.DoubleVar(value=0.2)
        self.subplot_hspace = tk.DoubleVar(value=0.2)
        self.x_label_pad = tk.DoubleVar(value=4.0)
        self.y_label_pad = tk.DoubleVar(value=4.0)
        self.y2_label_pad = tk.DoubleVar(value=4.0)

        # right axis enable
        self.enable_right_axis = tk.BooleanVar(value=False)
        self.dpi = 100

        # build UI
        self.settings_frame = tk.Frame(self.root)
        self.settings_frame.pack(
            side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10, expand=True
        )
        self.create_scrollable_settings()
        self.create_widgets()

    def create_scrollable_settings(self):
        canvas = tk.Canvas(self.settings_frame)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb = tk.Scrollbar(self.settings_frame, orient="vertical", command=canvas.yview)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb = tk.Scrollbar(self.settings_frame, orient="horizontal", command=canvas.xview)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        canvas.bind('<Configure>',
                    lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        frame = tk.Frame(canvas)
        frame.bind('<Enter>',
                   lambda e: canvas.bind_all(
                       "<MouseWheel>",
                       lambda ev: canvas.yview_scroll(int(-1*(ev.delta/120)), "units")
                   ))
        frame.bind('<Leave>', lambda e: canvas.unbind_all("<MouseWheel>"))
        canvas.create_window((0, 0), window=frame, anchor="nw")
        self.scrollable_frame = frame

    def create_widgets(self):
        fig_frame = tk.Frame(self.scrollable_frame)
        fig_frame.pack(pady=10, padx=10, fill=tk.X)

        # Row 0: Limits
        tk.Label(fig_frame, text="X Limits (min,max):").grid(row=0, column=0)
        tk.Entry(fig_frame, textvariable=self.x_limits).grid(row=0, column=1)
        tk.Label(fig_frame, text="Y Limits (min,max):").grid(row=0, column=2)
        tk.Entry(fig_frame, textvariable=self.y_limits).grid(row=0, column=3)
        tk.Label(fig_frame, text="Right Y Limits (min,max):").grid(row=0, column=4)
        tk.Entry(fig_frame, textvariable=self.y2_limits).grid(row=0, column=5)

        # Row 1: Labels
        tk.Label(fig_frame, text="X Label:").grid(row=1, column=0)
        tk.Entry(fig_frame, textvariable=self.x_label).grid(row=1, column=1)
        tk.Label(fig_frame, text="Y Label:").grid(row=1, column=2)
        tk.Entry(fig_frame, textvariable=self.y_label).grid(row=1, column=3)
        tk.Label(fig_frame, text="Right Y Label:").grid(row=1, column=4)
        tk.Entry(fig_frame, textvariable=self.y2_label).grid(row=1, column=5)

        # Row 2: Title
        tk.Label(fig_frame, text="Title:").grid(row=2, column=0)
        tk.Entry(fig_frame, textvariable=self.fig_title).grid(row=2, column=1)

        # Row 3: Scales
        tk.Label(fig_frame, text="X Scale:").grid(row=3, column=0)
        tk.OptionMenu(fig_frame, self.x_scale_option,
                      "linear", "log10", "log2").grid(row=3, column=1)
        tk.Label(fig_frame, text="Y Scale:").grid(row=3, column=2)
        tk.OptionMenu(fig_frame, self.y_scale_option,
                      "linear", "log10", "log2").grid(row=3, column=3)
        tk.Label(fig_frame, text="Right Y Scale:").grid(row=3, column=4)
        tk.OptionMenu(fig_frame, self.y2_scale_option,
                      "linear", "log10", "log2").grid(row=3, column=5)

        # Row 4: Tick formats
        tk.Label(fig_frame, text="X Tick Format:").grid(row=4, column=0)
        tk.Entry(fig_frame, textvariable=self.x_tick_format).grid(row=4, column=1)
        tk.Label(fig_frame, text="Y Tick Format:").grid(row=4, column=2)
        tk.Entry(fig_frame, textvariable=self.y_tick_format).grid(row=4, column=3)
        tk.Label(fig_frame, text="Right Y Tick Format:").grid(row=4, column=4)
        tk.Entry(fig_frame, textvariable=self.y2_tick_format).grid(row=4, column=5)

        # Row 5-6: Begin/end and every value ticks
        tk.Checkbutton(fig_frame, text="Show X begin/end",
                       variable=self.show_begin_end_x).grid(row=5, column=0)
        tk.Checkbutton(fig_frame, text="Show Y begin/end",
                       variable=self.show_begin_end_y).grid(row=5, column=2)
        tk.Checkbutton(fig_frame, text="Print every X value",
                       variable=self.print_every_value_x).grid(row=6, column=0)
        tk.Checkbutton(fig_frame, text="Print every Y value",
                       variable=self.print_every_value_y).grid(row=6, column=2)

        # Row 7-10: Font & legend size/location, bold, color, right-axis toggle
        tk.Label(fig_frame, text="Font:").grid(row=7, column=0)
        tk.OptionMenu(
            fig_frame, self.font_option,
            "Times New Roman", "Arial", "sans-serif", "serif", "monospace",
            "fantasy", "cursive"
        ).grid(row=7, column=1)
        tk.Label(fig_frame, text="Font Size:").grid(row=7, column=2)
        tk.Entry(fig_frame, textvariable=self.font_size).grid(row=7, column=3)
        tk.Label(fig_frame, text="Tick Font Size:").grid(row=7, column=4)
        tk.Entry(fig_frame, textvariable=self.tick_font_size).grid(row=7, column=5)

        tk.Label(fig_frame, text="Legend Font Size:").grid(row=8, column=0)
        tk.Entry(fig_frame, textvariable=self.legend_font_size).grid(row=8, column=1)
        tk.Label(fig_frame, text="Legend Location:").grid(row=8, column=2)
        tk.OptionMenu(
            fig_frame, self.legend_location,
            'upper left', 'upper right', 'lower left', 'lower right', 'best'
        ).grid(row=8, column=3)

        tk.Checkbutton(fig_frame, text="Show Legend",
                       variable=self.show_legend).grid(row=9, column=0)
        tk.Label(fig_frame, text="2nd Axis Legend Location:").grid(row=9, column=1)
        tk.OptionMenu(
            fig_frame, self.legend2_location,
            'upper left', 'upper right', 'lower left', 'lower right', 'best'
        ).grid(row=9, column=2)

        tk.Checkbutton(fig_frame, text="Bold", variable=self.bold).grid(row=10, column=0)
        tk.Label(fig_frame, text="Text Color:").grid(row=10, column=1)
        tk.Button(fig_frame, text="Choose Color",
                  command=self.choose_text_color).grid(row=10, column=2)
        tk.Checkbutton(fig_frame, text="Enable Right Y-Axis",
                       variable=self.enable_right_axis).grid(row=10, column=3)

        # Row 11-13: Axis styling, figure size and saved bounding box
        tk.Label(fig_frame, text="Axis Thickness:").grid(row=11, column=0)
        tk.Entry(fig_frame, textvariable=self.axis_thickness).grid(row=11, column=1)
        tk.Label(fig_frame, text="Tick Thickness:").grid(row=11, column=2)
        tk.Entry(fig_frame, textvariable=self.tick_thickness).grid(row=11, column=3)
        tk.Label(fig_frame, text="Tick Length:").grid(row=12, column=0)
        tk.Entry(fig_frame, textvariable=self.tick_length).grid(row=12, column=1)
        tk.Label(fig_frame, text="Figure Width (in):").grid(row=12, column=2)
        tk.Entry(fig_frame, textvariable=self.figure_width_inches).grid(row=12, column=3)
        tk.Label(fig_frame, text="Figure Height (in):").grid(row=12, column=4)
        tk.Entry(fig_frame, textvariable=self.figure_height_inches).grid(row=12, column=5)
        tk.Label(fig_frame, text="Saved Bounding Box:").grid(row=13, column=0)
        tk.OptionMenu(
            fig_frame, self.save_bbox_inches, "none", "tight"
        ).grid(row=13, column=1)

        # Buttons
        btn_frame = tk.Frame(self.scrollable_frame)
        btn_frame.pack(pady=10, fill=tk.X)
        tk.Button(btn_frame, text="Load CSV File", command=self.load_csv_file).grid(row=0, column=0)
        tk.Button(btn_frame, text="Plot CSV Data", command=self.plot_csv_data).grid(row=0, column=1)
        tk.Button(btn_frame, text="Save Figure", command=self.save_figure).grid(row=0, column=2)
        tk.Button(btn_frame, text="Save State", command=self.save_state).grid(row=0, column=3)
        tk.Button(btn_frame, text="Load State", command=self.load_state).grid(row=0, column=4)

        self.csv_file_frame = tk.Frame(self.scrollable_frame)
        self.csv_file_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def choose_text_color(self):
        c = colorchooser.askcolor(title="Choose Text Color")[1]
        if c:
            self.text_color.set(c)

    def load_csv_file(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files","*.csv")])
        if path:
            data, headers = load_csv_data(path)
            frame = CSVFrame(self.csv_file_frame, data, headers, path, self)
            frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            self.csv_frames.append(frame)
            messagebox.showinfo("File Loaded", f"Loaded {path}")

    def _on_figure_draw(self, event):
        """
        Copies the subplot layout into the settings on each draw of the figure.
        """

        if hasattr(self, 'fig') and event.canvas.figure is self.fig:
            self._capture_subplot_layout()

    def on_plot_window_close(self):
        """
        Reset plot window and secondary axis on close.
        """

        if self.plot_window and self.plot_window.winfo_exists():
            self._capture_subplot_layout()
            if self._layout_sync_cid is not None:
                self.fig.canvas.mpl_disconnect(self._layout_sync_cid)
                self._layout_sync_cid = None
            self.plot_window.destroy()
        self.plot_window = None
        self.ax2 = None

    def get_plot_window(self):
        if self.plot_window is None or not self.plot_window.winfo_exists():
            self.plot_window = tk.Toplevel(self.root)
            self.plot_window.title("Plot Window")
            if self.suppress_windows:
                self.plot_window.withdraw()
            self.plot_window.protocol("WM_DELETE_WINDOW", self.on_plot_window_close)
            toolbar_frame = tk.Frame(self.plot_window)
            toolbar_frame.pack(side=tk.TOP, fill=tk.X)
            self.fig, self.ax = plt.subplots(figsize=self._get_figure_size())
            self.ax2 = None
            self._apply_subplot_layout()
            self.plot_canvas = FigureCanvasTkAgg(self.fig, master=self.plot_window)
            self._layout_sync_cid = self.fig.canvas.mpl_connect(
                'draw_event', self._on_figure_draw
            )
            canvas_widget = self.plot_canvas.get_tk_widget()
            width_inches, height_inches = self._get_figure_size()
            canvas_widget.configure(
                width=round(width_inches * self.fig.dpi),
                height=round(height_inches * self.fig.dpi),
            )
            canvas_widget.pack(fill=tk.BOTH, expand=True)
            nav = NavigationToolbar2Tk(self.plot_canvas, toolbar_frame)
            nav.update()
            tk.Button(toolbar_frame, text="Configure Subplots", command=self.configure_subplots).pack(side=tk.LEFT)
            tk.Button(toolbar_frame, text="Edit Params", command=self.edit_parameters).pack(side=tk.LEFT)
            # Start with the window at the figure size
            self.plot_window.update_idletasks()
            self.plot_window.state("normal")
            self.plot_window.geometry(
                f"{self.plot_window.winfo_reqwidth()}x"
                f"{self.plot_window.winfo_reqheight()}"
            )

        # Twin y axis for the right axis
        if self.enable_right_axis.get() and self.ax2 is None:
            self.ax2 = self.ax.twinx()
        if not self.enable_right_axis.get():
            self.ax2 = None

        return self.plot_window

    def _get_figure_size(self):
        """
        Figure width and height in inches, 6.4 by 4.8 if not valid.
        """

        try:
            width = float(self.figure_width_inches.get())
            height = float(self.figure_height_inches.get())
        except (TypeError, ValueError, tk.TclError):
            return 6.4, 4.8
        if not (np.isfinite(width) and np.isfinite(height)) or min(width, height) <= 0:
            return 6.4, 4.8
        return width, height

    def _capture_figure_size(self):
        if hasattr(self, "fig"):
            width, height = self.fig.get_size_inches()
            self.figure_width_inches.set(float(width))
            self.figure_height_inches.set(float(height))

    def _capture_subplot_layout(self):
        """
        Copies the subplot margins, spacing and label pads of the figure into the settings.
        """

        if not hasattr(self, 'fig'):
            return
        subplotpars = self.fig.subplotpars
        self.subplot_left.set(subplotpars.left)
        self.subplot_right.set(subplotpars.right)
        self.subplot_top.set(subplotpars.top)
        self.subplot_bottom.set(subplotpars.bottom)
        self.subplot_wspace.set(subplotpars.wspace)
        self.subplot_hspace.set(subplotpars.hspace)
        self.x_label_pad.set(self.ax.xaxis.labelpad)
        self.y_label_pad.set(self.ax.yaxis.labelpad)
        if self.ax2:
            self.y2_label_pad.set(self.ax2.yaxis.labelpad)

    def _apply_subplot_layout(self):
        left, right = self.subplot_left.get(), self.subplot_right.get()
        bottom, top = self.subplot_bottom.get(), self.subplot_top.get()
        if not (0.0 <= left < right <= 1.0 and 0.0 <= bottom < top <= 1.0):
            return False
        self.fig.subplots_adjust(
            left=left, right=right, top=top, bottom=bottom,
            wspace=self.subplot_wspace.get(), hspace=self.subplot_hspace.get(),
        )
        self.ax.xaxis.labelpad = self.x_label_pad.get()
        self.ax.yaxis.labelpad = self.y_label_pad.get()
        if self.ax2:
            self.ax2.yaxis.labelpad = self.y2_label_pad.get()
        return True

    def configure_subplots(self):
        self.get_plot_window()
        self._capture_subplot_layout()
        win = tk.Toplevel(self.plot_window)
        win.title("Configure Subplots")

        def update(*_):
            if self._apply_subplot_layout():
                self.plot_canvas.draw_idle()

        controls = (
            ("Left Margin", self.subplot_left, 0.0, 1.0, 0.01),
            ("Right Margin", self.subplot_right, 0.0, 1.0, 0.01),
            ("Top Margin", self.subplot_top, 0.0, 1.0, 0.01),
            ("Bottom Margin", self.subplot_bottom, 0.0, 1.0, 0.01),
            ("Horizontal Spacing", self.subplot_wspace, 0.0, 1.0, 0.01),
            ("Vertical Spacing", self.subplot_hspace, 0.0, 1.0, 0.01),
            ("X Label Offset", self.x_label_pad, -50.0, 50.0, 1.0),
            ("Y Label Offset", self.y_label_pad, -50.0, 50.0, 1.0),
        )
        for label, variable, minimum, maximum, resolution in controls:
            tk.Label(win, text=label).pack()
            tk.Scale(
                win, variable=variable, orient=tk.HORIZONTAL,
                from_=minimum, to=maximum, resolution=resolution, command=update,
            ).pack(fill=tk.X)
        if self.ax2:
            tk.Label(win, text="Right Y Label Offset").pack()
            tk.Scale(
                win, variable=self.y2_label_pad, orient=tk.HORIZONTAL,
                from_=-50.0, to=50.0, resolution=1.0, command=update,
            ).pack(fill=tk.X)
        tk.Button(win, text="Close", command=win.destroy).pack(pady=5)

    def _get_text_style(self):
        try:
            font_size = float(self.font_size.get())
        except (TypeError, ValueError):
            font_size = 12.0
        return (
            font_size,
            'bold' if self.bold.get() else 'normal',
            self.font_option.get(),
            self.text_color.get(),
        )

    def _get_tick_font_size(self):
        """
        Tick font size, or the text font size if none is given.
        """

        raw_value = self.tick_font_size.get().strip()
        if raw_value:
            try:
                size = float(raw_value)
                if np.isfinite(size) and size > 0.0:
                    return size
            except (TypeError, ValueError):
                pass
        return self._get_text_style()[0]

    def _style_plot_text(self):
        _, font_weight, family, color = self._get_text_style()
        tick_font_size = self._get_tick_font_size()
        style_axis_text(self.ax.xaxis, tick_font_size, font_weight, family, color)
        style_axis_text(self.ax.yaxis, tick_font_size, font_weight, family, color)
        if self.ax2:
            style_axis_text(self.ax2.yaxis, tick_font_size, font_weight, family, color)

    def edit_parameters(self):
        newx = simpledialog.askstring("Edit Params", "X label:", initialvalue=self.ax.get_xlabel())
        newy = simpledialog.askstring("Edit Params", "Y label:", initialvalue=self.ax.get_ylabel())
        newt = simpledialog.askstring("Edit Params", "Title:", initialvalue=self.ax.get_title())
        if newx is not None:
            self.ax.set_xlabel(newx, color=self.text_color.get())
            self.x_label.set(newx)
        if newy is not None:
            self.ax.set_ylabel(newy, color=self.text_color.get())
            self.y_label.set(newy)
        if newt is not None:
            self.ax.set_title(newt, color=self.text_color.get())
            self.fig_title.set(newt)
        self.plot_canvas.draw()

    def apply_general_settings(self):
        ax1 = self.ax
        # X & Y limits
        for raw_limits, setter, label in (
            (self.x_limits.get(), ax1.set_xlim, "X"),
            (self.y_limits.get(), ax1.set_ylim, "Y"),
        ):
            if not raw_limits:
                continue
            try:
                values = [float(value) for value in raw_limits.split(',')]
                if len(values) != 2:
                    raise ValueError
                setter(*values)
            except (TypeError, ValueError):
                messagebox.showerror("Error", f"Invalid {label} limits")

        # font/style for axis & title
        font_size, font_weight, family, color = self._get_text_style()
        tick_font_size = self._get_tick_font_size()
        apply_axis_scale(
            ax1, 'x', self.x_scale_option.get(),
            log_tick_style=self.x_log_tick_style.get(),
            minor_ticks=self.x_minor_ticks.get(),
        )
        apply_axis_scale(
            ax1, 'y', self.y_scale_option.get(),
            log_tick_style=self.y_log_tick_style.get(),
            minor_ticks=self.y_minor_ticks.get(),
        )
        ax1.set_xlabel(
            self.x_label.get(), fontsize=font_size, fontweight=font_weight,
            family=family, color=color, labelpad=self.x_label_pad.get(),
        )
        ax1.set_ylabel(
            self.y_label.get(), fontsize=font_size, fontweight=font_weight,
            family=family, color=color, labelpad=self.y_label_pad.get(),
        )
        ax1.set_title(
            self.fig_title.get(), fontsize=font_size, fontweight=font_weight,
            family=family, color=color,
        )
        for spine in ax1.spines.values():
            spine.set_linewidth(self.axis_thickness.get())
            spine.set_color(color)
        ax1.xaxis.set_tick_params(
            width=self.tick_thickness.get(), length=self.tick_length.get(), colors=color,
            direction=self.tick_direction.get(), top=self.tick_top.get(),
        )
        ax1.yaxis.set_tick_params(
            width=self.tick_thickness.get(), length=self.tick_length.get(), colors=color,
            direction=self.tick_direction.get(), right=self.tick_right.get(),
        )
        apply_tick_format(ax1, 'x', self.x_tick_format.get(), self.x_scale_option.get())
        apply_tick_format(ax1, 'y', self.y_tick_format.get(), self.y_scale_option.get())
        style_axis_text(ax1.xaxis, tick_font_size, font_weight, family, color)
        style_axis_text(ax1.yaxis, tick_font_size, font_weight, family, color)

        # right axis styling
        if self.ax2:
            ax2 = self.ax2
            if self.y2_limits.get():
                try:
                    limits = [float(value) for value in self.y2_limits.get().split(',')]
                    if len(limits) != 2:
                        raise ValueError
                    ax2.set_ylim(*limits)
                except (TypeError, ValueError):
                    messagebox.showerror("Error", "Invalid Right Y limits")
            apply_axis_scale(
                ax2, 'y', self.y2_scale_option.get(),
                log_tick_style=self.y_log_tick_style.get(),
                minor_ticks=self.y_minor_ticks.get(),
            )
            ax2.set_ylabel(
                self.y2_label.get(), fontsize=font_size, fontweight=font_weight,
                family=family, color=color, labelpad=self.y2_label_pad.get(),
            )
            for spine in ax2.spines.values():
                spine.set_linewidth(self.axis_thickness.get())
                spine.set_color(color)
            ax2.yaxis.set_tick_params(
                width=self.tick_thickness.get(), length=self.tick_length.get(), colors=color,
                direction=self.tick_direction.get(), right=self.tick_right.get(),
            )
            apply_tick_format(
                ax2, 'y', self.y2_tick_format.get(), self.y2_scale_option.get()
            )
            style_axis_text(ax2.yaxis, tick_font_size, font_weight, family, color)
        self._apply_subplot_layout()

    def _resolve_axis_format(self, axis_name):
        global_variable = self.x_tick_format if axis_name == 'x' else self.y_tick_format
        selected = global_variable.get().strip()
        if selected:
            return selected
        attribute = 'x_format' if axis_name == 'x' else 'y_format'
        candidates = {
            getattr(frame, attribute).get().strip()
            for frame in self.csv_frames
            if getattr(frame, attribute).get().strip()
        }
        if len(candidates) > 1:
            messagebox.showwarning(
                "Conflicting tick formats",
                f"Multiple per-series {axis_name.upper()} formats were supplied, "
                "the first one is used.",
            )
        return sorted(candidates)[0] if candidates else ""

    @staticmethod
    def _parse_limits(raw_limits):
        if not raw_limits:
            return None
        try:
            values = [float(value.strip()) for value in raw_limits.split(',')]
        except (TypeError, ValueError):
            return None
        return tuple(values) if len(values) == 2 else None

    @staticmethod
    def _every_value_formatter(format_string):
        if (format_string or '').strip().lower() == 'scientific':
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_scientific(True)
            formatter.set_powerlimits((0, 0))
            return formatter
        return make_safe_str_formatter(format_string) or FuncFormatter(
            lambda value, _position: f"{value:g}"
        )

    def _apply_every_value_ticks(self, axes, which, values, format_string, scale):
        values = _unique_sorted(values)
        if normalize_scale_name(scale) != 'linear':
            values = [value for value in values if value > 0]
        setter = getattr(axes, f"set_{which}ticks")
        setter(values)
        axis = getattr(axes, f"{which}axis")
        axis.set_major_formatter(self._every_value_formatter(format_string))
        axis.set_minor_formatter(NullFormatter())

    def _include_end_ticks(self, axes, which, raw_limits, scale):
        parsed = self._parse_limits(raw_limits)
        getter = getattr(axes, f"get_{which}lim")
        setter = getattr(axes, f"set_{which}lim")
        tick_getter = getattr(axes, f"get_{which}ticks")
        tick_setter = getattr(axes, f"set_{which}ticks")
        lower, upper = parsed if parsed is not None else getter()
        endpoints = [lower, upper]
        if normalize_scale_name(scale) != 'linear':
            endpoints = [value for value in endpoints if value > 0]
        ticks = _unique_sorted(
            [value for value in tick_getter() if lower <= value <= upper] + endpoints
        )
        tick_setter(ticks)
        setter(lower, upper)

    def plot_csv_data(self):
        if not self.csv_frames:
            messagebox.showerror("Error", "No CSV loaded.")
            return

        self.get_plot_window()
        self._capture_subplot_layout()
        self.ax.clear()
        if self.ax2:
            self.ax2.clear()

        # Values of all curves for the every-value ticks
        x_values = []
        y_values_left = []
        y_values_right = []
        for frame in self.csv_frames:
            x_column, y_column = frame.x_column.get(), frame.y_column.get()
            if x_column not in frame.csv_data or y_column not in frame.csv_data:
                messagebox.showerror("Error", f"Missing {x_column}/{y_column}")
                continue
            try:
                # Offset first, then the scale factor
                x = [
                    (float(value) + frame.x_offset.get()) * frame.x_scale_factor.get()
                    for value in frame.csv_data[x_column]
                ]
                y = [
                    (float(value) + frame.y_offset.get()) * frame.y_scale_factor.get()
                    for value in frame.csv_data[y_column]
                ]
            except (TypeError, ValueError):
                messagebox.showerror("Error", f"Non-numeric {x_column}/{y_column}")
                continue
            # Right axis if enabled for this file
            axes = (
                self.ax2
                if self.enable_right_axis.get() and frame.use_right_axis.get()
                else self.ax
            )
            x_values.extend(x)
            (y_values_right if axes is self.ax2 else y_values_left).extend(y)
            axes.plot(
                x, y, label=frame.legend.get(), color=frame.line_color.get(),
                linewidth=frame.line_width.get(), linestyle=frame.line_style.get(),
                marker=None if frame.marker_type.get() == 'None' else frame.marker_type.get(),
                markersize=frame.marker_size.get(), alpha=frame.alpha.get(),
            )

        # Tick formats of the plot or of the files
        x_format = self._resolve_axis_format('x')
        y_format = self._resolve_axis_format('y')
        self.x_tick_format.set(x_format)
        self.y_tick_format.set(y_format)
        self.apply_general_settings()
        # Ticks at every data value if chosen
        if self.print_every_value_x.get():
            self._apply_every_value_ticks(
                self.ax, 'x', x_values, x_format, self.x_scale_option.get()
            )
        if self.print_every_value_y.get():
            self._apply_every_value_ticks(
                self.ax, 'y', y_values_left, y_format, self.y_scale_option.get()
            )
            if self.ax2 and y_values_right:
                self._apply_every_value_ticks(
                    self.ax2, 'y', y_values_right, self.y2_tick_format.get(),
                    self.y2_scale_option.get(),
                )
        # Ticks at both ends of each axis
        if self.show_begin_end_x.get():
            self._include_end_ticks(
                self.ax, 'x', self.x_limits.get(), self.x_scale_option.get()
            )
        if self.show_begin_end_y.get():
            self._include_end_ticks(
                self.ax, 'y', self.y_limits.get(), self.y_scale_option.get()
            )
            if self.ax2:
                self._include_end_ticks(
                    self.ax2, 'y', self.y2_limits.get(), self.y2_scale_option.get()
                )
        self._style_plot_text()

        # get legend font size
        try:
            legend_font_size = float(self.legend_font_size.get())
        except (TypeError, ValueError):
            legend_font_size = 10.0
        # Legends of the left and right axis
        if self.show_legend.get():
            handles, _ = self.ax.get_legend_handles_labels()
            if handles:
                self.ax.legend(
                    loc=self.legend_location.get(), fontsize=legend_font_size,
                    frameon=self.legend_frameon.get(),
                    framealpha=self.legend_framealpha.get(),
                    edgecolor=self.legend_edgecolor.get(),
                )
            if self.ax2:
                handles, _ = self.ax2.get_legend_handles_labels()
                if handles:
                    self.ax2.legend(
                        loc=self.legend2_location.get(), fontsize=legend_font_size,
                        frameon=self.legend_frameon.get(),
                        framealpha=self.legend_framealpha.get(),
                        edgecolor=self.legend_edgecolor.get(),
                    )
        self.plot_canvas.draw()

    def save_figure(self):
        if not self.plot_window or not self.plot_window.winfo_exists():
            messagebox.showerror("Error", "No plot to save.")
            return
        selected_type = tk.StringVar(master=self.root, value="PNG")
        path = filedialog.asksaveasfilename(
            filetypes=FIGURE_FILE_TYPES,
            typevariable=selected_type,
        )
        if path:
            requested_extension = figure_extension_from_dialog(selected_type.get())
            path = ensure_filename_extension(
                path, requested_extension, FIGURE_EXTENSIONS
            )
            # Pixel size from the figure size and dpi
            default_width = round(self.figure_width_inches.get() * self.dpi)
            default_height = round(self.figure_height_inches.get() * self.dpi)
            res = simpledialog.askstring(
                "Resolution", "Enter WxH e.g. 1920x1080:",
                initialvalue=f"{default_width}x{default_height}",
            )
            if res:
                try:
                    w, h = map(int,res.split('x'))
                    self.save_figure_to_path(path, width_pixels=w, height_pixels=h)
                    messagebox.showinfo("Saved",f"Saved {path}")
                except (OSError, TypeError, ValueError) as exc:
                    messagebox.showerror(
                        "Error", f"Could not save figure: {exc}"
                    )

    def save_figure_to_path(self, path, *, width_pixels=None, height_pixels=None):
        """
        Saves the figure at the width and height of the settings or of the given pixels.
        """

        path = str(path)
        path = ensure_filename_extension(path, ".pdf", FIGURE_EXTENSIONS)
        output_extension = next(
            extension for extension in FIGURE_EXTENSIONS
            if path.lower().endswith(extension)
        )
        if (width_pixels is None) != (height_pixels is None):
            raise ValueError("both width_pixels and height_pixels are required")
        if width_pixels is None:
            width_inches, height_inches = self._get_figure_size()
        else:
            if min(int(width_pixels), int(height_pixels)) <= 0:
                raise ValueError("figure dimensions must be positive")
            width_inches = int(width_pixels) / self.dpi
            height_inches = int(height_pixels) / self.dpi

        # Save at this size, then restore the displayed size
        displayed_size = tuple(self.fig.get_size_inches())
        try:
            self.fig.set_size_inches(width_inches, height_inches, forward=False)
            self._apply_subplot_layout()
            self.fig.savefig(
                path, dpi=self.dpi,
                format=output_extension.removeprefix('.'),
                bbox_inches=(
                    "tight" if self.save_bbox_inches.get() == "tight" else None
                ),
            )
        finally:
            self.fig.set_size_inches(*displayed_size, forward=False)
            self._apply_subplot_layout()
        return path

    def save_state(self):
        if self.plot_window and self.plot_window.winfo_exists():
            self._capture_subplot_layout()
            self._capture_figure_size()
        # Settings of the plot and of each CSV file
        state = {
            'schema': PLOT_STATE_SCHEMA,
            'version': PLOT_STATE_VERSION,
            'csv_frames': [cf.get_state() for cf in self.csv_frames],
            'x_limits': self.x_limits.get(), 'y_limits': self.y_limits.get(), 'y2_limits': self.y2_limits.get(),
            'x_label': self.x_label.get(), 'y_label': self.y_label.get(), 'y2_label': self.y2_label.get(),
            'fig_title': self.fig_title.get(),
            'x_scale_option': self.x_scale_option.get(), 'y_scale_option': self.y_scale_option.get(), 'y2_scale_option': self.y2_scale_option.get(),
            'font_option': self.font_option.get(), 'font_size': self.font_size.get(),
            'tick_font_size': self.tick_font_size.get(),
            'legend_font_size': self.legend_font_size.get(), 'legend_location': self.legend_location.get(),
            'show_legend': self.show_legend.get(),
            'legend_frameon': self.legend_frameon.get(),
            'legend_framealpha': self.legend_framealpha.get(),
            'legend_edgecolor': self.legend_edgecolor.get(),
            'legend2_location': self.legend2_location.get(), 'bold': self.bold.get(),
            'text_color': self.text_color.get(), 'axis_thickness': self.axis_thickness.get(),
            'tick_thickness': self.tick_thickness.get(), 'tick_length': self.tick_length.get(),
            'tick_direction': self.tick_direction.get(),
            'tick_top': self.tick_top.get(), 'tick_right': self.tick_right.get(),
            'x_log_tick_style': self.x_log_tick_style.get(),
            'y_log_tick_style': self.y_log_tick_style.get(),
            'x_minor_ticks': self.x_minor_ticks.get(),
            'y_minor_ticks': self.y_minor_ticks.get(),
            'save_bbox_inches': self.save_bbox_inches.get(),
            'figure_width_inches': self.figure_width_inches.get(),
            'figure_height_inches': self.figure_height_inches.get(),
            'x_tick_format': self.x_tick_format.get(),
            'y_tick_format': self.y_tick_format.get(),
            'y2_tick_format': self.y2_tick_format.get(),
            'print_every_value_x': self.print_every_value_x.get(),
            'print_every_value_y': self.print_every_value_y.get(),
            'show_begin_end_x': self.show_begin_end_x.get(),
            'show_begin_end_y': self.show_begin_end_y.get(),
            'subplot_left': self.subplot_left.get(),
            'subplot_right': self.subplot_right.get(),
            'subplot_top': self.subplot_top.get(),
            'subplot_bottom': self.subplot_bottom.get(),
            'subplot_wspace': self.subplot_wspace.get(),
            'subplot_hspace': self.subplot_hspace.get(),
            'x_label_pad': self.x_label_pad.get(),
            'y_label_pad': self.y_label_pad.get(),
            'y2_label_pad': self.y2_label_pad.get(),
            'enable_right_axis': self.enable_right_axis.get(), 'dpi': self.dpi
        }
        path = filedialog.asksaveasfilename(filetypes=[("JSON","*.json")])
        if path:
            path = ensure_filename_extension(path, ".json", (".json",))
            try:
                validate_plot_state(state)
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(state, f, allow_nan=False)
            except (OSError, TypeError, ValueError) as exc:
                messagebox.showerror("Error", f"Could not save state:\n{exc}")
                return
            messagebox.showinfo("Saved","State saved.")

    def load_state(self):
        path = filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if not path:
            return
        self.load_state_path(path, prompt_for_csv=True, notify=True)

    def load_state_path(
        self, path, *, prompt_for_csv=False, notify=True, raise_errors=False
    ):
        """
        Loads a state file and its CSV files, then plots them.
        """

        try:
            st = load_plot_state(path)
        except (OSError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            if raise_errors:
                raise
            messagebox.showerror(
                "Unsafe or invalid state",
                f"The state was rejected and no settings were changed:\n{exc}",
            )
            return False

        # Read every CSV file before changing the settings
        resolved_frames = []
        try:
            for cst in st['csv_frames']:
                newp = cst['file_path']
                if prompt_for_csv:
                    selected = filedialog.askopenfilename(
                        title=f"Choose new CSV for {cst['legend']}",
                        filetypes=[("CSV", "*.csv")],
                    )
                    if selected:
                        newp = selected
                data, headers = load_csv_data(newp)
                resolved_frames.append((cst, newp, data, headers))
        except (OSError, ValueError) as exc:
            if raise_errors:
                raise
            messagebox.showerror(
                "Could not load CSV data",
                f"The state was not applied:\n{exc}",
            )
            return False

        # Replace the CSV panels
        for cf in self.csv_frames:
            cf.destroy()
        self.csv_frames.clear()

        for cst, newp, data, headers in resolved_frames:
            cf = CSVFrame(self.csv_file_frame,data,headers,newp,self)
            cf.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            cf.set_state(cst)
            self.csv_frames.append(cf)

        # Plot settings from the state
        self.x_limits.set(st.get('x_limits',''))
        self.y_limits.set(st.get('y_limits',''))
        self.y2_limits.set(st.get('y2_limits',''))
        self.x_label.set(st.get('x_label',''))
        self.y_label.set(st.get('y_label',''))
        self.y2_label.set(st.get('y2_label',''))
        self.fig_title.set(st.get('fig_title',''))
        self.x_scale_option.set(st.get('x_scale_option','linear'))
        self.y_scale_option.set(st.get('y_scale_option','linear'))
        self.y2_scale_option.set(st.get('y2_scale_option','linear'))
        self.font_option.set(st.get('font_option','sans-serif'))
        self.font_size.set(st.get('font_size','12'))
        self.tick_font_size.set(st.get('tick_font_size', ''))
        self.legend_font_size.set(st.get('legend_font_size','10'))
        self.legend_location.set(st.get('legend_location','upper left'))
        self.show_legend.set(st.get('show_legend', True))
        self.legend_frameon.set(st.get('legend_frameon', True))
        self.legend_framealpha.set(st.get('legend_framealpha', 0.8))
        self.legend_edgecolor.set(st.get('legend_edgecolor', '0.8'))
        self.legend2_location.set(st.get('legend2_location','upper right'))
        self.bold.set(st.get('bold',False))
        self.text_color.set(st.get('text_color','#000000'))
        self.axis_thickness.set(st.get('axis_thickness',1.0))
        self.tick_thickness.set(st.get('tick_thickness',1.0))
        self.tick_length.set(st.get('tick_length',5.0))
        self.tick_direction.set(st.get('tick_direction', 'out'))
        self.tick_top.set(st.get('tick_top', False))
        self.tick_right.set(st.get('tick_right', False))
        self.x_log_tick_style.set(st.get('x_log_tick_style', 'plain'))
        self.y_log_tick_style.set(st.get('y_log_tick_style', 'plain'))
        self.x_minor_ticks.set(st.get('x_minor_ticks', True))
        self.y_minor_ticks.set(st.get('y_minor_ticks', True))
        self.save_bbox_inches.set(st.get('save_bbox_inches', 'none'))
        self.figure_width_inches.set(st.get('figure_width_inches', 6.4))
        self.figure_height_inches.set(st.get('figure_height_inches', 4.8))
        self.x_tick_format.set(st.get('x_tick_format', ''))
        self.y_tick_format.set(st.get('y_tick_format', ''))
        self.y2_tick_format.set(st.get('y2_tick_format', ''))
        self.print_every_value_x.set(st.get('print_every_value_x', False))
        self.print_every_value_y.set(st.get('print_every_value_y', False))
        self.show_begin_end_x.set(st.get('show_begin_end_x', False))
        self.show_begin_end_y.set(st.get('show_begin_end_y', False))
        self.subplot_left.set(st.get('subplot_left', 0.125))
        self.subplot_right.set(st.get('subplot_right', 0.9))
        self.subplot_top.set(st.get('subplot_top', 0.88))
        self.subplot_bottom.set(st.get('subplot_bottom', 0.11))
        self.subplot_wspace.set(st.get('subplot_wspace', 0.2))
        self.subplot_hspace.set(st.get('subplot_hspace', 0.2))
        self.x_label_pad.set(st.get('x_label_pad', 4.0))
        self.y_label_pad.set(st.get('y_label_pad', 4.0))
        self.y2_label_pad.set(st.get('y2_label_pad', 4.0))
        self.enable_right_axis.set(st.get('enable_right_axis',False))
        self.dpi = st.get('dpi',100)
        if self.plot_window and self.plot_window.winfo_exists():
            self.fig.set_size_inches(*self._get_figure_size(), forward=True)
            self._apply_subplot_layout()

        if notify:
            messagebox.showinfo(
                "Loaded",
                "State loaded. Saved calculators were restored but not "
                "applied.",
            )
        self.plot_csv_data()
        return True
