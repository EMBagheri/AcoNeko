#!/usr/bin/env python3
"""
XY plotter for CSV files with a GUI and JSON state files.
"""

import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox, simpledialog
import matplotlib.pyplot as plt
import matplotlib.cm as cm
plt.rc('font', family='serif')
plt.rcParams['mathtext.fontset'] = 'cm'

import json
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import csv
import numpy as np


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
            result = eval(expr, {"np": np}, arrs)
            result = np.array(result, dtype=float)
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

        self.calc_container = tk.Frame(self)
        self.calc_container.grid(
            row=0, column=4, rowspan=8, padx=10, pady=5
        )
        tk.Button(self, text="Add Calculator",
                  command=self.add_calculator).grid(row=8, column=4, pady=10)
        tk.Button(self, text="Remove CSV",
                  command=self.remove_csv_file).grid(
            row=9, column=0, columnspan=4, pady=10
        )

    def add_calculator(self, name="", expression=""):
        calc = CalculatorFrame(self.calc_container, self, name, expression)
        calc.pack(fill=tk.X, padx=5, pady=5)
        self.calculators.append(calc)
        if expression:
            calc.apply_calc()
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
            'calculators': [c.get_state() for c in self.calculators]
        }

    def set_state(self, st):
        self.x_column.set(st['x_column']); self.y_column.set(st['y_column'])
        self.x_scale_factor.set(st['x_scale_factor']); self.y_scale_factor.set(st['y_scale_factor'])
        self.x_offset.set(st['x_offset']); self.y_offset.set(st['y_offset'])
        self.legend.set(st['legend']); self.line_color.set(st['line_color'])
        self.line_width.set(st['line_width']); self.marker_type.set(st['marker_type'])
        self.marker_size.set(st['marker_size']); self.line_style.set(st['line_style'])
        self.use_right_axis.set(st.get('use_right_axis', False))
        for calc_st in st.get('calculators', []):
            self.add_calculator(calc_st['name'], calc_st['expression'])


class PlotApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Plot GUI")
        self.csv_frames = []
        self.plot_window = None
        self.ax2 = None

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
        self.legend_font_size = tk.StringVar(value="10")
        self.legend_location = tk.StringVar(value="upper left")
        self.legend2_location = tk.StringVar(value="upper right")
        self.bold = tk.BooleanVar()
        self.text_color = tk.StringVar(value="#000000")
        self.axis_thickness = tk.DoubleVar(value=1.0)
        self.tick_thickness = tk.DoubleVar(value=1.0)
        self.tick_length = tk.DoubleVar(value=5.0)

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
        tk.OptionMenu(fig_frame, self.x_scale_option, "linear", "log").grid(row=3, column=1)
        tk.Label(fig_frame, text="Y Scale:").grid(row=3, column=2)
        tk.OptionMenu(fig_frame, self.y_scale_option, "linear", "log").grid(row=3, column=3)
        tk.Label(fig_frame, text="Right Y Scale:").grid(row=3, column=4)
        tk.OptionMenu(fig_frame, self.y2_scale_option, "linear", "log").grid(row=3, column=5)

        tk.Label(fig_frame, text="Font:").grid(row=4, column=0)
        tk.OptionMenu(
            fig_frame, self.font_option,
            "Times New Roman", "Arial", "sans-serif", "serif", "monospace", "fantasy", "cursive"
        ).grid(row=4, column=1)
        tk.Label(fig_frame, text="Font Size:").grid(row=4, column=2)
        tk.Entry(fig_frame, textvariable=self.font_size).grid(row=4, column=3)

        tk.Label(fig_frame, text="Legend Font Size:").grid(row=5, column=0)
        tk.Entry(fig_frame, textvariable=self.legend_font_size).grid(row=5, column=1)
        tk.Label(fig_frame, text="Legend Location:").grid(row=5, column=2)
        tk.OptionMenu(
            fig_frame, self.legend_location,
            'upper left', 'upper right', 'lower left', 'lower right', 'best'
        ).grid(row=5, column=3)

        tk.Label(fig_frame, text="2nd Axis Legend Location:").grid(row=6, column=0)
        tk.OptionMenu(
            fig_frame, self.legend2_location,
            'upper left', 'upper right', 'lower left', 'lower right', 'best'
        ).grid(row=6, column=1)

        tk.Checkbutton(fig_frame, text="Bold", variable=self.bold).grid(row=7, column=0)
        tk.Label(fig_frame, text="Text Color:").grid(row=7, column=1)
        tk.Button(fig_frame, text="Choose Color", command=self.choose_text_color).grid(row=7, column=2)
        tk.Checkbutton(fig_frame, text="Enable Right Y-Axis", variable=self.enable_right_axis).grid(row=7, column=3)

        tk.Label(fig_frame, text="Axis Thickness:").grid(row=8, column=0)
        tk.Entry(fig_frame, textvariable=self.axis_thickness).grid(row=8, column=1)
        tk.Label(fig_frame, text="Tick Thickness:").grid(row=8, column=2)
        tk.Entry(fig_frame, textvariable=self.tick_thickness).grid(row=8, column=3)
        tk.Label(fig_frame, text="Tick Length:").grid(row=9, column=0)
        tk.Entry(fig_frame, textvariable=self.tick_length).grid(row=9, column=1)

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

    def on_plot_window_close(self):
        """
        Reset plot window and secondary axis on close.
        """

        if self.plot_window:
            self.plot_window.destroy()
        self.plot_window = None
        self.ax2 = None

    def get_plot_window(self):
        if self.plot_window is None or not self.plot_window.winfo_exists():
            self.plot_window = tk.Toplevel(self.root)
            self.plot_window.title("Plot Window")
            self.plot_window.protocol("WM_DELETE_WINDOW", self.on_plot_window_close)
            toolbar_frame = tk.Frame(self.plot_window)
            toolbar_frame.pack(side=tk.TOP, fill=tk.X)
            self.fig, self.ax = plt.subplots()
            self.ax2 = None
            self.plot_canvas = FigureCanvasTkAgg(self.fig, master=self.plot_window)
            self.plot_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            nav = NavigationToolbar2Tk(self.plot_canvas, toolbar_frame)
            nav.update()
            tk.Button(toolbar_frame, text="Configure Subplots", command=self.configure_subplots).pack(side=tk.LEFT)
            tk.Button(toolbar_frame, text="Edit Params", command=self.edit_parameters).pack(side=tk.LEFT)

        # Twin y axis for the right axis
        if self.enable_right_axis.get() and self.ax2 is None:
            self.ax2 = self.ax.twinx()
        if not self.enable_right_axis.get():
            self.ax2 = None

        return self.plot_window

    def configure_subplots(self):
        win = tk.Toplevel(self.plot_window)
        win.title("Configure Subplots")
        left, right, top, bottom = (
            self.fig.subplotpars.left,
            self.fig.subplotpars.right,
            self.fig.subplotpars.top,
            self.fig.subplotpars.bottom
        )
        lv, rv, tv, bv = (
            tk.DoubleVar(value=left),
            tk.DoubleVar(value=right),
            tk.DoubleVar(value=top),
            tk.DoubleVar(value=bottom)
        )
        def upd(*_):
            self.fig.subplots_adjust(left=lv.get(), right=rv.get(), top=tv.get(), bottom=bv.get())
            self.plot_canvas.draw()

        for text, var in [("Left", lv), ("Right", rv), ("Top", tv), ("Bottom", bv)]:
            tk.Label(win, text=f"{text} Margin").pack()
            tk.Scale(win, from_=0, to=1, resolution=0.01, orient=tk.HORIZONTAL, variable=var, command=lambda _: upd()).pack(fill=tk.X)

        tk.Button(win, text="Close", command=win.destroy).pack()

    def edit_parameters(self):
        newx = simpledialog.askstring("Edit Params", "X label:", initialvalue=self.ax.get_xlabel())
        newy = simpledialog.askstring("Edit Params", "Y label:", initialvalue=self.ax.get_ylabel())
        newt = simpledialog.askstring("Edit Params", "Title:", initialvalue=self.ax.get_title())
        if newx is not None:
            self.ax.set_xlabel(newx, color=self.text_color.get()); self.x_label.set(newx)
        if newy is not None:
            self.ax.set_ylabel(newy, color=self.text_color.get()); self.y_label.set(newy)
        if newt is not None:
            self.ax.set_title(newt, color=self.text_color.get()); self.fig_title.set(newt)
        self.plot_canvas.draw()

    def apply_general_settings(self):
        ax1 = self.ax
        xl = self.x_limits.get().split(',')
        if len(xl) == 2:
            try:
                ax1.set_xlim(float(xl[0]), float(xl[1]))
            except:
                messagebox.showerror("Error", "Invalid X limits")
        yl = self.y_limits.get().split(',')
        if len(yl) == 2:
            try:
                ax1.set_ylim(float(yl[0]), float(yl[1]))
            except:
                messagebox.showerror("Error", "Invalid Y limits")

        fs = float(self.font_size.get()) if self.font_size.get().isdigit() else 12
        fw = 'bold' if self.bold.get() else 'normal'
        fam = self.font_option.get()

        ax1.set_xscale(self.x_scale_option.get()); ax1.set_yscale(self.y_scale_option.get())
        ax1.set_xlabel(self.x_label.get(), fontsize=fs, fontweight=fw, family=fam, color=self.text_color.get())
        ax1.set_ylabel(self.y_label.get(), fontsize=fs, fontweight=fw, family=fam, color=self.text_color.get())
        ax1.set_title(self.fig_title.get(), fontsize=fs, fontweight=fw, family=fam, color=self.text_color.get())

        for lbl in ax1.get_xticklabels() + ax1.get_yticklabels():
            lbl.set_fontsize(fs); lbl.set_fontweight(fw); lbl.set_family(fam); lbl.set_color(self.text_color.get())
        for spine in ax1.spines.values():
            spine.set_linewidth(self.axis_thickness.get()); spine.set_color(self.text_color.get())
        ax1.xaxis.set_tick_params(width=self.tick_thickness.get(), length=self.tick_length.get(), colors=self.text_color.get())
        ax1.yaxis.set_tick_params(width=self.tick_thickness.get(), length=self.tick_length.get(), colors=self.text_color.get())

        # right axis styling
        if self.ax2:
            ax2 = self.ax2
            yl2 = self.y2_limits.get().split(',')
            if len(yl2) == 2:
                try:
                    ax2.set_ylim(float(yl2[0]), float(yl2[1]))
                except:
                    messagebox.showerror("Error", "Invalid Right Y limits")
            ax2.set_yscale(self.y2_scale_option.get())
            ax2.set_ylabel(self.y2_label.get(), fontsize=fs, fontweight=fw, family=fam, color=self.text_color.get())
            for lbl in ax2.get_yticklabels():
                lbl.set_fontsize(fs); lbl.set_fontweight(fw); lbl.set_family(fam); lbl.set_color(self.text_color.get())
            for spine in ax2.spines.values():
                spine.set_linewidth(self.axis_thickness.get()); spine.set_color(self.text_color.get())
            ax2.yaxis.set_tick_params(width=self.tick_thickness.get(), length=self.tick_length.get(), colors=self.text_color.get())

    def plot_csv_data(self):
        if not self.csv_frames:
            messagebox.showerror("Error", "No CSV loaded.")
            return

        self.get_plot_window()
        self.ax.clear()
        if self.ax2:
            self.ax2.clear()

        for fr in self.csv_frames:
            xcol, ycol = fr.x_column.get(), fr.y_column.get()
            if xcol not in fr.csv_data or ycol not in fr.csv_data:
                messagebox.showerror("Error", f"Missing {xcol}/{ycol}")
                continue
            try:
                x = [(float(v) + fr.x_offset.get()) * fr.x_scale_factor.get()
                     for v in fr.csv_data[xcol]]
                y = [(float(v) + fr.y_offset.get()) * fr.y_scale_factor.get()
                     for v in fr.csv_data[ycol]]
            except ValueError:
                messagebox.showerror("Error", f"Non-numeric {xcol}/{ycol}")
                continue

            axis = self.ax2 if (self.enable_right_axis.get() and fr.use_right_axis.get()) else self.ax
            axis.plot(
                x, y,
                label=fr.legend.get(),
                color=fr.line_color.get(),
                linewidth=fr.line_width.get(),
                linestyle=fr.line_style.get(),
                marker=None if fr.marker_type.get() == 'None' else fr.marker_type.get(),
                markersize=fr.marker_size.get()
            )

        # get legend font size
        try:
            lfs = float(self.legend_font_size.get())
        except ValueError:
            lfs = 10.0

        loc1 = self.legend_location.get()
        loc2 = self.legend2_location.get()

        self.apply_general_settings()
        self.ax.legend(loc=loc1, fontsize=lfs)
        if self.ax2:
            self.ax2.legend(loc=loc2, fontsize=lfs)
        self.plot_canvas.draw()

    def save_figure(self):
        if not self.plot_window or not self.plot_window.winfo_exists():
            messagebox.showerror("Error", "No plot to save.")
            return
        path = filedialog.askopenfilename(filetypes=[("PNG","*.png"),("SVG","*.svg"),("EPS","*.eps")])
        if path:
            res = simpledialog.askstring("Resolution","Enter WxH e.g. 1920x1080:")
            if res:
                try:
                    w, h = map(int,res.split('x'))
                    self.fig.set_size_inches(w/self.dpi, h/self.dpi)
                    self.fig.savefig(path, dpi=self.dpi, format=path.split('.')[-1], bbox_inches='tight')
                    messagebox.showinfo("Saved",f"Saved {path}")
                except:
                    messagebox.showerror("Error","Invalid resolution format.")

    def save_state(self):
        # Settings of the plot and of each CSV file
        state = {
            'csv_frames': [cf.get_state() for cf in self.csv_frames],
            'x_limits': self.x_limits.get(), 'y_limits': self.y_limits.get(), 'y2_limits': self.y2_limits.get(),
            'x_label': self.x_label.get(), 'y_label': self.y_label.get(), 'y2_label': self.y2_label.get(),
            'fig_title': self.fig_title.get(),
            'x_scale_option': self.x_scale_option.get(), 'y_scale_option': self.y_scale_option.get(), 'y2_scale_option': self.y2_scale_option.get(),
            'font_option': self.font_option.get(), 'font_size': self.font_size.get(),
            'legend_font_size': self.legend_font_size.get(), 'legend_location': self.legend_location.get(),
            'legend2_location': self.legend2_location.get(),'bold': self.bold.get(),
            'text_color': self.text_color.get(), 'axis_thickness': self.axis_thickness.get(),
            'tick_thickness': self.tick_thickness.get(),'tick_length': self.tick_length.get(),
            'enable_right_axis': self.enable_right_axis.get(), 'dpi': self.dpi
        }
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON","*.json")])
        if path:
            with open(path, 'w') as f:
                json.dump(state, f)
            messagebox.showinfo("Saved","State saved.")

    def load_state(self):
        path = filedialog.askopenfilename(filetypes=[("JSON","*.json")])
        if not path:
            return
        with open(path,'r') as f:
            st = json.load(f)
        for cf in self.csv_frames:
            cf.destroy()
        self.csv_frames.clear()

        for cst in st['csv_frames']:
            newp = filedialog.askopenfilename(title=f"Choose new CSV for {cst['legend']}", filetypes=[("CSV","*.csv")])
            if not newp:
                newp = cst['file_path']
            data, hdrs = load_csv_data(newp)
            cf = CSVFrame(self.csv_file_frame,data,hdrs,newp,self)
            cf.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
            cf.set_state(cst)
            self.csv_frames.append(cf)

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
        self.legend_font_size.set(st.get('legend_font_size','10'))
        self.legend_location.set(st.get('legend_location','upper left'))
        self.legend2_location.set(st.get('legend2_location','upper right'))
        self.bold.set(st.get('bold',False))
        self.text_color.set(st.get('text_color','#000000'))
        self.axis_thickness.set(st.get('axis_thickness',1.0))
        self.tick_thickness.set(st.get('tick_thickness',1.0))
        self.tick_length.set(st.get('tick_length',5.0))
        self.enable_right_axis.set(st.get('enable_right_axis',False))
        self.dpi = st.get('dpi',100)

        messagebox.showinfo("Loaded","State loaded.")
        self.plot_csv_data()
