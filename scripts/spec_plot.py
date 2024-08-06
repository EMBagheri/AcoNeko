import tkinter as tk
from tkinter import filedialog, messagebox, colorchooser, simpledialog
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat, wavfile
from scipy.signal import get_window
import os
import pandas as pd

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
        self.datasets = []
        
        self.create_widgets()
        
    def create_widgets(self):
        frame = tk.Frame(self.root)
        frame.pack(pady=10)
        
        tk.Label(frame, text="Frequency Resolution (Hz)").grid(row=0, column=0)
        tk.Entry(frame, textvariable=self.freq_res).grid(row=0, column=1)
        
        tk.Label(frame, text="Limit Frequency Min").grid(row=1, column=0)
        tk.Entry(frame, textvariable=self.freq_min).grid(row=1, column=1)
        
        tk.Label(frame, text="Limit Frequency Max").grid(row=2, column=0)
        tk.Entry(frame, textvariable=self.freq_max).grid(row=2, column=1)
        
        tk.Label(frame, text="Limits PSD Min").grid(row=3, column=0)
        tk.Entry(frame, textvariable=self.psd_min).grid(row=3, column=1)
        
        tk.Label(frame, text="Limits PSD Max").grid(row=4, column=0)
        tk.Entry(frame, textvariable=self.psd_max).grid(row=4, column=1)

        tk.Label(frame, text="Window Type").grid(row=5, column=0)
        tk.OptionMenu(frame, self.window_type, "hann", "hamming", "blackman", "bartlett", "nuttall", "blackmanharris").grid(row=5, column=1)
        
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)
        
        tk.Button(btn_frame, text="Add MAT File", command=lambda: self.load_file("mat")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Add NPZ File", command=lambda: self.load_file("npz")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Add WAV File", command=lambda: self.load_file("wav")).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Remove Selected File", command=self.remove_file).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Apply", command=self.apply_settings).pack(side=tk.LEFT, padx=5)
        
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
                "filetype": filetype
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
            self.file_listbox.insert(tk.END, dataset["legend"])
    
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
            
            if filetype == "mat":
                data = loadmat(file_path)
                t = data.get('t')
                p = data.get('p')
            elif filetype == "npy":
                data = np.load(file_path, allow_pickle=True).item()
                t = data.get('t')
                p = data.get('p')
            elif filetype == "npz":
                data = np.load(file_path)
                # Extract time_vector and aco_pressure
                if 'time_vector' not in data or 'aco_pressure' not in data:
                    messagebox.showerror("Error", "Expected keys 'time_vector' and 'aco_pressure' not found in .npz file")
                    continue
                t = data['time_vector']
                p = data['aco_pressure'].T
            elif filetype == "wav":
                fs, p = wavfile.read(file_path)
                t = np.arange(len(p)) / fs
                #peak normalization
                #p = p / np.max(np.abs(p))
                #rms normalization
                p = p / np.sqrt(np.mean(p**2))/1000
            else:
                continue
            
            if t is None or p is None:
                messagebox.showerror("Error", f"Invalid data in file {file_path}")
                continue
            
            t = t.flatten() * t_scale
            if p.ndim > 1:
                p = p[:,col] * p_scale
                #print(f"p.shape is {p.shape}")
            else:
                p = p.flatten() * p_scale
            
            if len(t) < 2 or len(p) < 2:
                messagebox.showerror("Error", f"Insufficient data in file {file_path}")
                continue
            
            dt = t[1] - t[0]
            win_len = int(1 / self.freq_res.get() / dt)
            f, psd, spsd, info = self.compsd(t, p, window=win_len, olap=0.5)
            
            plt.semilogx(f, 10 * np.log10(psd / (2e-5) ** 2), color=color, label=legend, marker=marker, linestyle=linestyle, linewidth=linewidth)

        plt.xlim(self.freq_min.get(), self.freq_max.get())
        plt.ylim(self.psd_min.get(), self.psd_max.get())
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("SPL (dB)")
        plt.legend()
        plt.grid(True)
        plt.show()

    def compsd(self, t, x, window, olap):
        n = len(t)
        dt = t[1] - t[0]
        fs = 1.0 / dt
        N = 2 ** int(np.floor(np.log2(window)))
        delta = int((1.0 - olap) * N)
        nwin = (n - N) // delta + 1
        
        if nwin < 1:
            return np.array([]), np.array([]), np.array([]), {}
        
        H = get_window(self.window_type.get(), N)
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

if __name__ == "__main__":
    root = tk.Tk()
    app = PSDApp(root)
    root.mainloop()
