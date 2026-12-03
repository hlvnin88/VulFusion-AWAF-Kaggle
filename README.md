
## Kaggle Experimental Tutorials

### Prerequisites

- Kaggle Notebook
- GPU Accelerator: T4 x2
- Internet access: Enabled

### Table II — Dataset Preparation and Statistics

Run the following commands in a single Kaggle notebook cell:

```python
%cd /kaggle/working/VulFusion-AWAF-Kaggle
!git pull origin main
%env FCRM_FRESH=1
%run tutorials/table_2.py
```

The tutorial automatically executes 14 steps, including:

- GPU environment verification
- Repository synchronization
- Dependency installation
- Tree-sitter compilation and validation
- Dataset downloading
- Data preprocessing
- Dataset verification
- Table II generation and display

Features:

- Real-time execution dashboard
- Overall progress percentage
- Individual step status
- Live execution logs
- Execution time tracking
- Separate experimental and reference statistics

### Table III — In-domain Performance Evaluation

Coming soon.

### Table IV — Performance Comparison with Baseline Models

Coming soon.

### Table V — Cross-dataset Performance Evaluation

Coming soon.
