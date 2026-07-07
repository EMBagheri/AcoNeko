#!/usr/bin/env python3
import tkinter as tk
from tkinter import filedialog, messagebox, colorchooser, simpledialog
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat, wavfile
from scipy.signal import get_window
import os
import json

from .npz_signal import load_npz_signal

class PSDApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PSD GUI")

        self.freq_res = tk.DoubleVar(value=10.0)
        self.freq_min = tk.DoubleVar(value=1.0)
        self.freq_max = tk.DoubleVar(value=10000.0)
        self.psd_min = tk.DoubleVar(value=-100.0)
        self.psd_max = tk.DoubleVar(value=100.0)
        self.window_type = tk.StringVar(value="hann")

        self.x_axis_scale = tk.StringVar(value="log")
        self.y_axis_scale = tk.StringVar(value="linear")

        self.datasets = []

        # Font size variables for plot items
        self.font_axis_label = tk.DoubleVar(value=12.0)
        self.font_axis_numbers = tk.DoubleVar(value=10.0)
        self.font_legend = tk.DoubleVar(value=10.0)

        # Bold checkboxes for each text element
        self.font_axis_label_bold = tk.BooleanVar(value=False)
        self.font_axis_numbers_bold = tk.BooleanVar(value=False)
        self.font_legend_bold = tk.BooleanVar(value=False)

        # Customizable axis labels
        self.x_axis_label_text = tk.StringVar(value="Frequency (Hz)")
        self.y_axis_label_text = tk.StringVar(value="SPL (dB)")

        self.create_widgets()

    def create_widgets(self):
        frame = tk.Frame(self.root)
        frame.pack(pady=10)

        tk.Label(frame, text="Frequency Resolution (Hz)").grid(row=0, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.freq_res, width=10).grid(row=0, column=1)

        tk.Label(frame, text="Limit Frequency Min").grid(row=1, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.freq_min, width=10).grid(row=1, column=1)

        tk.Label(frame, text="Limit Frequency Max").grid(row=2, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.freq_max, width=10).grid(row=2, column=1)

        tk.Label(frame, text="Limits PSD Min").grid(row=3, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.psd_min, width=10).grid(row=3, column=1)

        tk.Label(frame, text="Limits PSD Max").grid(row=4, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.psd_max, width=10).grid(row=4, column=1)

        tk.Label(frame, text="Window Type").grid(row=5, column=0, sticky="e")
        tk.OptionMenu(frame, self.window_type, "hann", "hamming", "blackman", "bartlett", "nuttall", "blackmanharris", "rectangle").grid(row=5, column=1)

        tk.Label(frame, text="X Axis Scale").grid(row=6, column=0, sticky="e")
        tk.OptionMenu(frame, self.x_axis_scale, "linear", "log").grid(row=6, column=1)

        tk.Label(frame, text="Y Axis Scale").grid(row=7, column=0, sticky="e")
        tk.OptionMenu(frame, self.y_axis_scale, "linear", "log").grid(row=7, column=1)

        # Font size options along with bold checkbuttons
        tk.Label(frame, text="Axis Label Font Size").grid(row=8, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.font_axis_label, width=10).grid(row=8, column=1)
        tk.Checkbutton(frame, text="Bold", variable=self.font_axis_label_bold).grid(row=8, column=2)

        tk.Label(frame, text="Axis Numbers Font Size").grid(row=9, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.font_axis_numbers, width=10).grid(row=9, column=1)
        tk.Checkbutton(frame, text="Bold", variable=self.font_axis_numbers_bold).grid(row=9, column=2)

        tk.Label(frame, text="Legend Font Size").grid(row=10, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.font_legend, width=10).grid(row=10, column=1)
        tk.Checkbutton(frame, text="Bold", variable=self.font_legend_bold).grid(row=10, column=2)

        # Axis label text entries
        tk.Label(frame, text="X Axis Label").grid(row=11, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.x_axis_label_text, width=15).grid(row=11, column=1)

        tk.Label(frame, text="Y Axis Label").grid(row=12, column=0, sticky="e")
        tk.Entry(frame, textvariable=self.y_axis_label_text, width=15).grid(row=12, column=1)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Add MAT File", command=lambda: self.load_file("mat")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Add NPZ File", command=lambda: self.load_file("npz")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Add WAV File", command=lambda: self.load_file("wav")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Remove Selected File", command=self.remove_file).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Apply", command=self.apply_settings).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Save State", command=self.save_state).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Load State", command=self.load_state).pack(side=tk.LEFT, padx=5)

        self.file_listbox = tk.Listbox(self.root, selectmode=tk.SINGLE)
        self.file_listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.file_listbox.bind("<Button-3>", self.show_context_menu)

        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Edit Legend", command=self.edit_legend)
        self.context_menu.add_command(label="Edit Color", command=self.edit_color)
        self.context_menu.add_command(label="Edit Marker", command=self.edit_marker)
        self.context_menu.add_command(label="Edit Linestyle", command=self.edit_linestyle)
        self.context_menu.add_command(label="Edit Linewidth", command=self.edit_linewidth)
        self.context_menu.add_command(label="Edit X Scale", command=self.edit_x_scale)
        self.context_menu.add_command(label="Edit Y Scale", command=self.edit_y_scale)
        self.context_menu.add_command(label="Edit Column Number", command=self.edit_column_number)
        self.context_menu.add_command(label="Toggle Complete Signal", command=self.toggle_complete_signal)

    def load_file(self, filetype):
        file_path = filedialog.askopenfilename(filetypes=[(filetype.upper() + " files", f"*.{filetype}")])
        if file_path:
            col = simpledialog.askinteger("Input", "Enter the column index to use (1-based index):", minvalue=1)
            p_scale = simpledialog.askfloat("Input", "Enter the scaling factor for p:", initialvalue=1.0)
            t_scale = simpledialog.askfloat("Input", "Enter the scaling factor for t:", initialvalue=1.0)
            color = colorchooser.askcolor(title="Choose plot color")[1]
            legend = os.path.basename(file_path)
            self.datasets.append({
                "file_path": file_path,
                "col": col - 1,
                "p_scale": p_scale,
                "t_scale": t_scale,
                "color": color,
                "legend": legend,
                "marker": None,
                "linestyle": '-',
                "linewidth": 1.0,
                "filetype": filetype,
                "only_complete_signal": False
            })
            self.file_listbox.insert(tk.END, legend)
            self.update_file_listbox()

    def remove_file(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            self.datasets.pop(selected_index[0])
            self.update_file_listbox()
        else:
            messagebox.showerror("Error", "No file selected")

    def update_file_listbox(self):
        self.file_listbox.delete(0, tk.END)
        for dataset in self.datasets:
            label = dataset["legend"]
            if dataset.get("only_complete_signal", False):
                label += " [complete]"
            self.file_listbox.insert(tk.END, label)

    def show_context_menu(self, event):
        try:
            self.file_listbox.selection_clear(0, tk.END)
            self.file_listbox.selection_set(self.file_listbox.nearest(event.y))
            self.context_menu.post(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()

    def edit_legend(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_legend = simpledialog.askstring("Input", "Enter new legend label:")
            if new_legend:
                self.datasets[selected_index[0]]["legend"] = new_legend
                self.update_file_listbox()
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_color(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_color = colorchooser.askcolor(title="Choose plot color")[1]
            if new_color:
                self.datasets[selected_index[0]]["color"] = new_color
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_marker(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            marker_options = ['.', ',', 'o', 'v', '^', '<', '>', '1', '2', '3', '4', 's', 'p', '*', 'h', 'H', '+', 'x', 'D', 'd', '|', '_', None]
            new_marker = simpledialog.askstring("Input", "Enter new marker (or 'None' for no marker):")
            if new_marker in marker_options:
                self.datasets[selected_index[0]]["marker"] = new_marker if new_marker != 'None' else None
            else:
                messagebox.showerror("Error", "Invalid marker option")
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_linestyle(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            linestyle_options = ['-', '--', '-.', ':']
            new_linestyle = simpledialog.askstring("Input", "Enter new linestyle ('-', '--', '-.', ':'):")
            if new_linestyle in linestyle_options:
                self.datasets[selected_index[0]]["linestyle"] = new_linestyle
            else:
                messagebox.showerror("Error", "Invalid linestyle option")
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_linewidth(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_linewidth = simpledialog.askfloat("Input", "Enter new linewidth:", minvalue=0.1)
            if new_linewidth is not None:
                self.datasets[selected_index[0]]["linewidth"] = new_linewidth
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_x_scale(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_t_scale = simpledialog.askfloat("Input", "Enter new scaling factor for t:")
            if new_t_scale is not None:
                self.datasets[selected_index[0]]["t_scale"] = new_t_scale
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_y_scale(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_p_scale = simpledialog.askfloat("Input", "Enter new scaling factor for p:")
            if new_p_scale is not None:
                self.datasets[selected_index[0]]["p_scale"] = new_p_scale
        else:
            messagebox.showerror("Error", "No file selected")

    def edit_column_number(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            new_col = simpledialog.askinteger("Input", "Enter new column index (1-based index):", minvalue=1)
            if new_col is not None:
                self.datasets[selected_index[0]]["col"] = new_col - 1
        else:
            messagebox.showerror("Error", "No file selected")

    def toggle_complete_signal(self):
        selected_index = self.file_listbox.curselection()
        if selected_index:
            dataset = self.datasets[selected_index[0]]
            dataset["only_complete_signal"] = not dataset.get("only_complete_signal", False)
            self.update_file_listbox()
        else:
            messagebox.showerror("Error", "No file selected")


    def _load_npz_time_complete(self, file_path, column=0):
        """
        Reads the start and end time of the complete signal from time_complete.
        """
        with np.load(file_path, allow_pickle=True) as data:
            if "time_complete" not in data.files:
                return None
            arr = np.asarray(data["time_complete"], dtype=float)

        if arr.ndim == 1:
            if arr.size < 2:
                return None
            time_complete = arr[:2]
        elif arr.ndim == 2 and arr.shape[1] == 2:
            if column < 0 or column >= arr.shape[0]:
                return None
            time_complete = arr[column, :]
        elif arr.ndim == 2 and arr.shape[0] == 2:
            if column < 0 or column >= arr.shape[1]:
                return None
            time_complete = arr[:, column]
        else:
            return None

        if time_complete.size < 2 or not np.all(np.isfinite(time_complete[:2])):
            return None
        if time_complete[0] > time_complete[1]:
            return None
        return time_complete[:2]

    def _apply_complete_signal_mask(self, dataset, t, p):
        """
        Masks t and p to the time_complete interval of an NPZ file.
        """
        if not dataset.get("only_complete_signal", False):
            return t, p, True
        file_path = dataset["file_path"]
        filetype = dataset["filetype"]
        t_scale = dataset["t_scale"]
        if filetype != "npz":
            messagebox.showerror("Error", "Complete-signal masking is only available for NPZ files with time_complete.")
            return t, p, False
        time_complete = self._load_npz_time_complete(file_path, column=dataset.get("col", 0))
        if time_complete is None:
            messagebox.showerror("Error", f"No valid time_complete found in file {file_path}")
            return t, p, False
        time_complete = time_complete * t_scale
        mask = (t >= time_complete[0]) & (t <= time_complete[1])
        if np.count_nonzero(mask) < 2:
            messagebox.showerror("Error", f"Complete signal interval has fewer than two samples in file {file_path}")
            return t, p, False
        return t[mask], p[mask], True

    def apply_settings(self):
        if not self.datasets:
            messagebox.showerror("Error", "No files loaded")
            return

        plt.figure()

        for dataset in self.datasets:
            file_path = dataset["file_path"]
            col = dataset["col"]
            p_scale = dataset["p_scale"]
            t_scale = dataset["t_scale"]
            color = dataset["color"]
            legend = dataset["legend"]
            marker = dataset["marker"]
            linestyle = dataset["linestyle"]
            linewidth = dataset["linewidth"]
            filetype = dataset["filetype"]

            # Read t and p by file type
            if filetype == "mat":
                data = loadmat(file_path)
                t = data.get('t')
                p = data.get('p')
            elif filetype == "npy":
                data = np.load(file_path, allow_pickle=True).item()
                t = data.get('t')
                p = data.get('p')
            elif filetype == "npz":
                try:
                    t, p, field_name = load_npz_signal(file_path, column=col)
                    col = 0
                except Exception as exc:
                    messagebox.showerror("Error", f"Could not read NPZ signal:\n{exc}")
                    continue
            elif filetype == "wav":
                fs, p = wavfile.read(file_path)
                t = np.arange(len(p)) / fs
            else:
                continue

            if t is None or p is None:
                messagebox.showerror("Error", f"Invalid data in file {file_path}")
                continue

            t = t.flatten() * t_scale
            if p.ndim > 1:
                p = p[:,col] * p_scale
            else:
                p = p.flatten() * p_scale

            # Keep only the complete signal if toggled
            t, p, ok = self._apply_complete_signal_mask(dataset, t, p)
            if not ok:
                continue

            if len(t) < 2 or len(p) < 2:
                messagebox.showerror("Error", f"Insufficient data in file {file_path}")
                continue

            dt = t[1] - t[0]
            win_len = int(1 / self.freq_res.get() / dt)
            f, psd, spsd, info = self.compsd(t, p, window=win_len, olap=0.5)

            yvals = 10 * np.log10(psd / (2e-5) ** 2)
            plt.plot(
                f, yvals,
                color=color,
                label=legend,
                marker=marker,
                linestyle=linestyle,
                linewidth=linewidth
            )

        ax = plt.gca()
        ax.set_xscale(self.x_axis_scale.get())
        ax.set_yscale(self.y_axis_scale.get())

        plt.xlim(self.freq_min.get(), self.freq_max.get())
        plt.ylim(self.psd_min.get(), self.psd_max.get())

        # Use custom axis labels and apply font sizes and bold settings
        plt.xlabel(
            self.x_axis_label_text.get(),
            fontsize=self.font_axis_label.get(),
            fontweight='bold' if self.font_axis_label_bold.get() else 'normal'
        )
        plt.ylabel(
            self.y_axis_label_text.get(),
            fontsize=self.font_axis_label.get(),
            fontweight='bold' if self.font_axis_label_bold.get() else 'normal'
        )

        leg = plt.legend(fontsize=self.font_legend.get())
        for text in leg.get_texts():
            text.set_fontweight('bold' if self.font_legend_bold.get() else 'normal')

        # Set tick label font sizes and boldness
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(self.font_axis_numbers.get())
            label.set_fontweight('bold' if self.font_axis_numbers_bold.get() else 'normal')

        plt.grid(True)
        plt.show()

    def compsd(self, t, x, window, olap):
        """
        Welch PSD of one signal with the window type of the menu.
        """

        n = len(t)
        dt = t[1] - t[0]
        fs = 1.0 / dt
        N = 2 ** int(np.floor(np.log2(window)))
        delta = int((1.0 - olap) * N)
        nwin = (n - N) // delta + 1

        if nwin < 1:
            return np.array([]), np.array([]), np.array([]), {}

        window_name = self.window_type.get()
        H = np.ones(N) if window_name == "rectangle" else get_window(window_name, N)
        H2 = np.sum(H ** 2)

        f = np.fft.rfftfreq(N, dt)
        psd = np.zeros(len(f))
        spsd = np.zeros(len(f))

        for i in range(nwin):
            xwin = x[i * delta:i * delta + N]
            xmean = np.mean(xwin)
            xH = (xwin - xmean) * H

            sxH = np.abs(np.fft.rfft(xH)) ** 2 / (fs * H2)
            if len(f) > 2:
                sxH[1:-1] *= 2.0

            psd += sxH
            spsd += sxH ** 2

        psd /= nwin
        spsd = np.sqrt((spsd - psd ** 2 / nwin) / (nwin - 1))

        info = {
            'n': len(x),
            'ntot': n,
            'nwin': nwin,
            'N': N,
            'fs': fs,
            'fres': fs / N,
            'dt': dt,
            'dT': N * dt,
            'trange': [t[-len(x)], t[-1]],
            'trange0': [t[0], t[-1]]
        }

        return f, psd, spsd, info

    def save_state(self):
        """
        Save the current state of the plot settings to a JSON file.
        """
        state = {
            "freq_res": self.freq_res.get(),
            "freq_min": self.freq_min.get(),
            "freq_max": self.freq_max.get(),
            "psd_min": self.psd_min.get(),
            "psd_max": self.psd_max.get(),
            "window_type": self.window_type.get(),
            "x_axis_scale": self.x_axis_scale.get(),
            "y_axis_scale": self.y_axis_scale.get(),
            "font_axis_label": self.font_axis_label.get(),
            "font_axis_label_bold": self.font_axis_label_bold.get(),
            "font_axis_numbers": self.font_axis_numbers.get(),
            "font_axis_numbers_bold": self.font_axis_numbers_bold.get(),
            "font_legend": self.font_legend.get(),
            "font_legend_bold": self.font_legend_bold.get(),
            "x_axis_label_text": self.x_axis_label_text.get(),
            "y_axis_label_text": self.y_axis_label_text.get(),
            "datasets": self.datasets
        }
        file_path = filedialog.asksaveasfilename(defaultextension=".json",
                                                 filetypes=[("JSON files", "*.json")])
        if file_path:
            try:
                with open(file_path, "w") as f:
                    json.dump(state, f, indent=4)
                messagebox.showinfo("State Saved", f"State saved to {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save state: {e}")

    def load_state(self):
        """
        Load the plot state from a JSON file and update the GUI accordingly.
        """
        file_path = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if file_path:
            try:
                with open(file_path, "r") as f:
                    state = json.load(f)
                self.freq_res.set(state.get("freq_res", 10.0))
                self.freq_min.set(state.get("freq_min", 1.0))
                self.freq_max.set(state.get("freq_max", 10000.0))
                self.psd_min.set(state.get("psd_min", -100.0))
                self.psd_max.set(state.get("psd_max", 100.0))
                self.window_type.set(state.get("window_type", "hann"))
                self.x_axis_scale.set(state.get("x_axis_scale", "log"))
                self.y_axis_scale.set(state.get("y_axis_scale", "linear"))
                self.font_axis_label.set(state.get("font_axis_label", 12.0))
                self.font_axis_label_bold.set(state.get("font_axis_label_bold", False))
                self.font_axis_numbers.set(state.get("font_axis_numbers", 10.0))
                self.font_axis_numbers_bold.set(state.get("font_axis_numbers_bold", False))
                self.font_legend.set(state.get("font_legend", 10.0))
                self.font_legend_bold.set(state.get("font_legend_bold", False))
                self.x_axis_label_text.set(state.get("x_axis_label_text", "Frequency (Hz)"))
                self.y_axis_label_text.set(state.get("y_axis_label_text", "SPL (dB)"))
                old_global_complete = state.get("only_complete_signal", False)
                self.datasets = state.get("datasets", [])
                for dataset in self.datasets:
                    dataset.setdefault("only_complete_signal", old_global_complete)
                self.update_file_listbox()
                messagebox.showinfo("State Loaded", f"State loaded from {file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not load state: {e}")
