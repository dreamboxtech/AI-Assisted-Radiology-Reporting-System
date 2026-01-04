import os
import base64
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk

from inference import InferenceEngine
from report_llm import generate_report_with_llava
from pdf_utils import export_report_pdf


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _default_paths():
    root = _repo_root()
    return {
        "models_dir": os.path.join(root, "models"),
        "outputs_dir": os.path.join(root, "outputs", "reports"),
    }


def _img_to_b64_png(image_path: str) -> str:
    img = Image.open(image_path).convert("RGB")
    # keep original size; WeasyPrint scales via CSS
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _html_report(patient_block: str, routing_block: str, llm_report: str, image_path: str) -> str:
    img_b64 = _img_to_b64_png(image_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{ font-family: Arial, sans-serif; }}
  .hdr {{ font-size: 18px; font-weight: bold; margin-bottom: 8px; }}
  .meta {{ color: #555; font-size: 12px; margin-bottom: 14px; }}
  pre {{ white-space: pre-wrap; font-size: 12px; }}
  img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 10px; }}
  .section-title {{ font-weight: bold; margin-top: 12px; }}
</style>
</head>
<body>
  <div class="hdr">Radiology Report (AI-assisted)</div>
  <div class="meta">Generated: {now}</div>

  <div class="section-title">Patient</div>
  <pre>{patient_block}</pre>

  <div class="section-title">Automated Routing / Classification</div>
  <pre>{routing_block}</pre>

  <div class="section-title">Narrative Report (LLM-assisted)</div>
  <pre>{llm_report}</pre>

  <div class="section-title">Image</div>
  <img src="data:image/png;base64,{img_b64}" />
</body>
</html>
"""


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Radiology Report GUI")
        self.geometry("1200x800")

        paths = _default_paths()
        self.models_dir = paths["models_dir"]
        self.outputs_dir = tk.StringVar(value=paths["outputs_dir"])

        # patient
        self.patient_name = tk.StringVar()
        self.patient_id = tk.StringVar()
        self.patient_age = tk.StringVar()
        self.patient_sex = tk.StringVar()

        # models
        self.gatekeeper_path = tk.StringVar(value=os.path.join(self.models_dir, "gatekeeper_model.pt"))
        self.tumor_path = tk.StringVar(value=os.path.join(self.models_dir, "brain_tumor_classifier.pt"))
        self.alz_path = tk.StringVar(value=os.path.join(self.models_dir, "alzheimers_classifier.pt"))

        self.engine = None

        # image + results
        self.image_path = tk.StringVar(value="")
        self.preview_imgtk = None
        self.routing_text = ""
        self.llm_text = ""

        # pdf options
        self.encrypt_pdf = tk.BooleanVar(value=False)
        self.pdf_password = tk.StringVar(value="")

        self._build_ui()

    def _build_ui(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Scrollable LEFT panel so bottom controls (Export PDF) never disappear
        left_container = ttk.Frame(root)
        left_container.pack(side="left", fill="y")

        left_canvas = tk.Canvas(left_container, width=420, highlightthickness=0)
        left_canvas.pack(side="left", fill="y", expand=False)

        left_scroll = ttk.Scrollbar(left_container, orient="vertical", command=left_canvas.yview)
        left_scroll.pack(side="right", fill="y")

        left_canvas.configure(yscrollcommand=left_scroll.set)

        left = ttk.Frame(left_canvas)
        left_window = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _on_left_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
            left_canvas.itemconfigure(left_window, width=left_canvas.winfo_width())

        left.bind("<Configure>", _on_left_configure)

        # mouse wheel scroll (Windows)
        def _on_mousewheel(e):
            left_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        left_canvas.bind_all("<MouseWheel>", _on_mousewheel)


        mid = ttk.Frame(root)
        mid.pack(side="left", fill="both", expand=True, padx=(12, 12))

        right = ttk.Frame(root)
        right.pack(side="right", fill="both", expand=True)


        # 1) patient intake
        ttk.Label(left, text="1) Patient Intake", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self._entry(left, "Name", self.patient_name)
        self._entry(left, "Patient ID", self.patient_id)
        self._entry(left, "Age", self.patient_age)
        self._entry(left, "Sex", self.patient_sex)

        ttk.Separator(left).pack(fill="x", pady=10)

        # 2) model load
        ttk.Label(left, text="2) Model Load", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self._path_picker(left, "Gatekeeper (.pt)", self.gatekeeper_path)
        self._path_picker(left, "Tumor (.pt)", self.tumor_path)
        self._path_picker(left, "Alzheimer (.pt)", self.alz_path)
        ttk.Button(left, text="Load Models", command=self.load_models).pack(fill="x", pady=(6, 0))

        ttk.Separator(left).pack(fill="x", pady=10)

        # 3) image selection
        ttk.Label(left, text="3) Choose MRI/CT Image", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Button(left, text="Select Image...", command=self.select_image).pack(fill="x")
        ttk.Label(left, textvariable=self.image_path, wraplength=380, foreground="#444").pack(anchor="w", pady=(4, 0))

        ttk.Separator(left).pack(fill="x", pady=10)

        # 4) analyze + route
        ttk.Label(left, text="4) Analyze & Route (Gatekeeper)", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        ttk.Button(left, text="Analyze", command=self.analyze).pack(fill="x")

        ttk.Separator(left).pack(fill="x", pady=10)

        # 5) report + pdf
        ttk.Label(left, text="5) Generate Report + Export PDF", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        out_row = ttk.Frame(left)
        out_row.pack(fill="x")
        ttk.Entry(out_row, textvariable=self.outputs_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(out_row, text="...", width=4, command=self.pick_output_dir).pack(side="right")

        enc_row = ttk.Frame(left)
        enc_row.pack(fill="x", pady=(3, 0))
        ttk.Checkbutton(enc_row, text="Encrypt PDF", variable=self.encrypt_pdf, command=self._toggle_pw).pack(side="left")

        self.pw_entry = ttk.Entry(left, textvariable=self.pdf_password, show="*")
        self.pw_entry.pack(fill="x", pady=(4, 0))
        self._toggle_pw()

        ttk.Button(left, text="Generate + Export PDF", command=self.generate_and_export).pack(fill="x", pady=(8, 0))

        # --------- MID column: Preview + Routing ----------
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(1, weight=0)
        mid.rowconfigure(3, weight=1)

        ttk.Label(mid, text="Image Preview", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")

        preview_frame = ttk.Frame(mid, height=360)
        preview_frame.grid(row=1, column=0, sticky="ew", pady=(6, 10))
        preview_frame.grid_propagate(False)

        self.preview_label = ttk.Label(preview_frame)
        self.preview_label.pack(expand=True)

        ttk.Label(mid, text="Routing / Classification", font=("Segoe UI", 11, "bold")).grid(row=2, column=0, sticky="w")

        route_frame = ttk.Frame(mid)
        route_frame.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        route_frame.columnconfigure(0, weight=1)
        route_frame.rowconfigure(0, weight=1)

        self.routing_box = tk.Text(route_frame, wrap="word")
        self.routing_box.grid(row=0, column=0, sticky="nsew")

        route_scroll = ttk.Scrollbar(route_frame, orient="vertical", command=self.routing_box.yview)
        route_scroll.grid(row=0, column=1, sticky="ns")

        self.routing_box.configure(yscrollcommand=route_scroll.set)

        # --------- RIGHT column: LLM Report (full-height) ----------
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        ttk.Label(right, text="LLM Report", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, sticky="w")

        llm_frame = ttk.Frame(right)
        llm_frame.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        llm_frame.columnconfigure(0, weight=1)
        llm_frame.rowconfigure(0, weight=1)

        self.llm_box = tk.Text(llm_frame, wrap="word", font=("Consolas", 10))
        self.llm_box.grid(row=0, column=0, sticky="nsew")

        llm_scroll = ttk.Scrollbar(llm_frame, orient="vertical", command=self.llm_box.yview)
        llm_scroll.grid(row=0, column=1, sticky="ns")

        self.llm_box.configure(yscrollcommand=llm_scroll.set)




    def _entry(self, parent, label, var):
        ttk.Label(parent, text=label).pack(anchor="w")
        ttk.Entry(parent, textvariable=var).pack(fill="x", pady=(0, 6))

    def _path_picker(self, parent, label, var):
        ttk.Label(parent, text=label).pack(anchor="w")
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(0, 6))
        ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="...", width=4, command=lambda: self._pick_file(var)).pack(side="right")

    def _pick_file(self, var):
        p = filedialog.askopenfilename(title="Select file", filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")])
        if p:
            var.set(p)

    def _toggle_pw(self):
        self.pw_entry.configure(state=("normal" if self.encrypt_pdf.get() else "disabled"))

    def pick_output_dir(self):
        d = filedialog.askdirectory(title="Select output directory")
        if d:
            self.outputs_dir.set(d)

    def load_models(self):
        try:
            self.engine = InferenceEngine(
                gatekeeper_path=self.gatekeeper_path.get(),
                tumor_path=self.tumor_path.get(),
                alz_path=self.alz_path.get(),
            )
            messagebox.showinfo("Models", "Models loaded successfully.")
        except Exception as e:
            messagebox.showerror("Models", str(e))

    def select_image(self):
        p = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"), ("All files", "*.*")],
        )
        if not p:
            return
        self.image_path.set(p)
        self._show_preview(p)

    def _show_preview(self, image_path: str):
        img = Image.open(image_path).convert("RGB")
        max_w, max_h = 760, 380
        w, h = img.size
        scale = min(max_w / w, max_h / h, 1.0)
        img = img.resize((int(w * scale), int(h * scale)))
        self.preview_imgtk = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=self.preview_imgtk)

    def analyze(self):
        if self.engine is None:
            messagebox.showwarning("Analyze", "Load models first.")
            return
        if not self.image_path.get():
            messagebox.showwarning("Analyze", "Select an image first.")
            return

        try:
            res = self.engine.analyze(self.image_path.get())
        except Exception as e:
            messagebox.showerror("Analyze", str(e))
            return

        # build routing summary text for UI + LLM
        route_probs = ", ".join([f"{k}={v:.3f}" for k, v in res.route_probs.items()])
        base = [
            f"Gatekeeper route: {res.route} (conf={res.route_confidence:.3f})",
            f"Gatekeeper probs: {route_probs}",
        ]

        if res.final is None:
            base.append("Final classifier: (none) — routed as normal.")
            self.routing_text = "\n".join(base)
        else:
            final_probs = ", ".join([f"{k}={v:.3f}" for k, v in res.final.probs.items()])
            base.extend([
                f"Final label: {res.final.label} (conf={res.final.confidence:.3f})",
                f"Final probs: {final_probs}",
            ])
            self.routing_text = "\n".join(base)

        self._set_text(self.routing_box, self.routing_text)

        # Generate LLM report immediately (per workflow)
        try:
            patient_ctx = self._patient_block()
            self.llm_text = generate_report_with_llava(
                image_path=self.image_path.get(),
                patient_context=patient_ctx,
                routing_summary=self.routing_text,
            )
        except Exception as e:
            self.llm_text = f"(LLM report generation failed)\n{e}"

        self._set_text(self.llm_box, self.llm_text)

    def _patient_block(self) -> str:
        return (
            f"Name: {self.patient_name.get()}\n"
            f"Patient ID: {self.patient_id.get()}\n"
            f"Age: {self.patient_age.get()}\n"
            f"Sex: {self.patient_sex.get()}"
        )

    def _set_text(self, widget: tk.Text, text: str):
        widget.delete("1.0", "end")
        widget.insert("1.0", text)

    def generate_and_export(self):
        if not self.image_path.get():
            messagebox.showwarning("Export", "Select an image first.")
            return
        if not self.routing_text:
            messagebox.showwarning("Export", "Run Analyze first.")
            return

        patient_block = self._patient_block()
        html = _html_report(patient_block, self.routing_text, self.llm_text, self.image_path.get())

        try:
            out = export_report_pdf(
                html=html,
                out_dir=self.outputs_dir.get(),
                base_name="radiology_report",
                encrypt=self.encrypt_pdf.get(),
                password=self.pdf_password.get(),
            )
        except Exception as e:
            messagebox.showerror("Export", str(e))
            return

        msg = f"Exported PDF:\n{out.pdf_path}"
        if out.encrypted_pdf_path:
            msg += f"\n\nEncrypted PDF:\n{out.encrypted_pdf_path}"
        messagebox.showinfo("Export", msg)


if __name__ == "__main__":
    App().mainloop()
