# AI-Assisted Radiology Reporting System

An end-to-end local system for automated analysis of brain imaging studies, combining
deep learning classifiers, a routing (gatekeeper) model, and a local multimodal
large language model for structured radiology report generation.

The system supports:
- Automated case routing (normal / tumor / Alzheimer’s)
- Tumor and Alzheimer’s disease classification
- Narrative radiology report generation
- PDF report export with optional encryption

---

## Project Structure

project_root/
├─ src/
│ ├─ radiology_report_gui.py # Main GUI application
│ ├─ inference.py # Model loading, routing, inference
│ ├─ report_llm.py # LLM-based report generation
│ └─ pdf_utils.py # PDF rendering and encryption
├─ models/
│ ├─ brain_tumor_classifier.pt
│ ├─ alzheimers_classifier.pt
│ └─ gatekeeper_model.pt
├─ outputs/
│ ├─ reports/ # Generated PDF reports
│ └─ screenshots/ # GUI screenshots for documentation
├─ requirements.txt
└─ README.md


---

## System Requirements

- Python 3.9 or newer
- Local graphical display (Windows, macOS, or Linux)
- Ollama installed locally with multimodal model support

Required Ollama model:

ollama pull llava:7b

Installation

Create and activate a virtual environment, then install dependencies:

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt


Running the Application

Launch the graphical interface:

python src/radiology_report_gui.py


Application Workflow

Enter patient information

Load trained model checkpoints

Select a brain MRI or CT image

Run automated analysis

Gatekeeper routes the case

Appropriate classifier is applied

Generate a narrative radiology report

Export the report as a PDF


Models

| Model File                  | Purpose                                                  |
| --------------------------- | -------------------------------------------------------- |
| `gatekeeper_model.pt`       | Routes cases into normal, tumor, or Alzheimer’s pathways |
| `brain_tumor_classifier.pt` | Classifies tumor type (glioma, meningioma, pituitary)    |
| `alzheimers_classifier.pt`  | Classifies Alzheimer’s severity (ND, VMD, MD, MoD)       |

All models are trained using PyTorch and EfficientNet-B3 architectures.

Output Artifacts

PDF Reports
Saved to outputs/reports/

GUI Screenshots
Saved to outputs/screenshots/ for documentation or presentation use


Notes

The system operates entirely offline once models are available.
The modular structure allows future expansion to additional conditions or imaging modalities.
Model checkpoints can be retrained or replaced without modifying the GUI logic.