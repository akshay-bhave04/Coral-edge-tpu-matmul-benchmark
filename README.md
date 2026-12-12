# Google Coral Edge TPU: Automated Matrix Multiplication Benchmarking

This repository contains a framework for generating TPU-optimized TFLite models and benchmarking their performance against a CPU using a central configuration system.

##  Project Structure
| File | Purpose |
| :--- | :--- |
| `settings.py` | Central config containing the `SIZE` constant for matrix dimensions ($N \times N$). |
| `generate_model.py` | Python script that reads `SIZE` and exports a compatible `.tflite` model. |
| `benchmark.py` | The main execution script comparing CPU vs. Edge TPU performance using the generated model. |
| `README.md` | Project documentation and setup guide. |

##  Configuration
Before running any scripts, you can adjust the workload by modifying the `SIZE` constant in `settings.py`:

```python
# settings.py
SIZE = 512  # Adjust this to change matrix dimensions (e.g., 256, 512, 1024)
```

##  Execution Workflow

### 1. Generate the TPU Model
Run the generation script to create a model specifically sized for the constant defined in your settings:
```bash
python generate_model.py
```
*Note: Ensure you have the `edgetpu_compiler` installed if you are compiling the model for the USB Accelerator.*

### 2. Run the Benchmark
Execute the comparison script to see the performance delta between your OptiPlex 3050 CPU and the Coral TPU:
```bash
python benchmark.py
```

##  Hardware Environment
- **Accelerator:** Google Coral USB Accelerator (Edge TPU)
- **Host Machine:** Desktop
- **Operating Systems:** Tested on Ubuntu 22.04 LTS and Windows 11

## Performance Analysis
The benchmark calculates the execution time for a matrix multiplication of size $SIZE \times SIZE$. 

| Device | Matrix Size | Avg Latency (ms) |
| :--- | :--- | :--- |
| **Intel CPU** | 1000x1000 | 811.8787 ms |
| **Intel CPU using Tensorflow** | 1000x1000 | 24.1737 ms |
| **Edge TPU** | 1000x1000 | 1.6163 ms|

---

##  Troubleshooting
- **Memory Errors:** If you set `SIZE` too high (e.g., > 10000), the Edge TPU may run out of on-chip memory.
- **USB Throughput:** For best results, ensure the Coral is plugged into a USB 3.0 port on the OptiPlex.



###  Virtual Environment Installation & Setup section:


### 1. Install Edge TPU Runtime
Follow the official Coral AI guide to install the drivers for your specific OS.
- **Linux:** `sudo apt-get install libedgetpu1-std`
- **Windows:** Install the `edgetpu_runtime` via the provided executable.

### 2. Python Environment Setup (Crucial)
The PyCoral API specifically requires **Python 3.6 to 3.9**. It will generally fail to install on newer versions (like Python 3.10+) without building from source. A virtual environment is highly recommended.

Setup the coral TPU USB accelerator if using first time on the system, follow instructions from : https://www.coral.ai/docs/accelerator/get-started

**For Linux (Ubuntu 22.04):**
Since Ubuntu 22.04 defaults to Python 3.10, you must install an older version first.
1. Install Python 3.9:
   ```bash
   sudo add-apt-repository ppa:deadsnakes/ppa
   sudo apt update
   sudo apt install python3.9 python3.9-venv python3.9-dev
   ```
2. Create and activate the virtual environment:
   ```bash
   python3.9 -m venv coral_env
   source coral_env/bin/activate
   ```

**For Windows 11:**
1. Download and install [Python 3.9](https://www.python.org/downloads/) (ensure you check "Add Python to PATH" during installation).
2. Create and activate the virtual environment:
   ```cmd
   py -3.9 -m venv coral_env
   coral_env\Scripts\activate
   ```

