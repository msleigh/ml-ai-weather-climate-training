# ML and AI for Weather, Climate and Environment Training

[![CI][ci-badge]][ci-link]

Personal working notes and exercises from ML/AI training for weather, climate and
environmental science, covering Python tooling, PyTorch, RAG, LLM agents, MLOps, CI/CD
and AI-based weather modelling.

This is a learning and synthesis repository, not a claim of originality for the course
material (which is attributed to its EUMETNET/DWD source — see
[Licence and copyright](#licence-and-copyright)). It consolidates that material into a
reproducible Python environment, runnable notebooks, CI-tested examples, and notes on
operationalising ML in scientific computing. The focus is on the problems that recur in
research infrastructure work: reproducibility, experiment tracking, GPU portability,
data formats, training pipelines, and reliable iteration.

**Status:** active learning repository; selected notes and examples are being cleaned up
for public readability.

## Quick start

One-command setup (requires [`uv`](https://docs.astral.sh/uv/) and Git):

```bash
git submodule update --init --recursive && uv venv && source .venv/bin/activate && uv sync
```

See [Course Scope](#course-scope) for the step-by-step version.

To skim a notebook from the original course:

```bash
uv run jupyter lab e-ai_ml2/course/code/code...
```

This opens the notebook, and Jupyter sets the kernel's working directory to the
notebook's own folder so any relative data paths inside resolve correctly.

Don't run cells inside the submodule copy. Executing a notebook writes outputs
and execution counts back into the `.ipynb` - this is reference material. To
run things, copy the notebook into `notebooks/` and run the copy. That also
gives a sandbox to tinker without touching upstream.

To open the main scratch notebook containing my work:

```bash
uv run jupyter lab notebooks/scratch.ipynb
```

To open the end-to-end RAG example (my version):

```bash
uv run jupyter lab notebooks/rag_openifs.ipynb
```

This OpenIFS RAG notebook currently implements indexing, retrieval, context
construction and local LLM answering; answer quality and embedding/ranking
strategy are still work-in-progress.

## Highlights

This is a work-in-progress, but starting to be useful.

The table of contents below is long; these are the most developed sections, worth a look first:

- **Retrieval-augmented generation (RAG)** (applied to OpenIFS) —
  [Lecture 7](#lecture-7---retrieval-augmented-generation-rag)
- **Transformers and LLMs built from scratch** (embeddings, attention, training) —
  [Lecture 6](#lecture-6---large-language-models)
- **Neural network architectures** (feed-forward, graph, convolutional, LSTM) —
  [Lecture 5](#lecture-5---neural-network-architectures)
- **PyTorch fundamentals and the training loop** —
  [Lecture 4](#lecture-4---basics-of-artificial-intelligence-and-machine-learning)
- **Weather/climate data formats** (GRIB/ecCodes, NetCDF, visualisation) —
  [Lecture 3](#lecture-3---eccodes-grib-open-data-netcdf-visualisation)
- **MLOps for scientific computing** — [Lecture 13](#lecture-13---mlops)

## Table of Contents

- [Quick start](#quick-start)
- [Highlights](#highlights)
- [Prerequisites](#prerequisites)
- [Course Scope](#course-scope)
- [Introduction](#introduction)
- [Lecture 1 - Python Startup: Basics](#lecture-1---python-startup-basics)
- [Lecture 2 - Jupyter Notebooks, APIs and Servers](#lecture-2---jupyter-notebooks-apis-and-servers)
    - [2.1 Jupyter notebooks](#21-jupyter-notebooks)
    - [2.2 APIs and API design](#22-apis-and-api-design)
    - [2.3 Fortran integration via `ctypes`](#23-fortran-integration-via-ctypes)
- [Lecture 3 - ecCodes, GRIB, Open Data, NetCDF, Visualisation](#lecture-3---eccodes-grib-open-data-netcdf-visualisation)
    - [3.1 ecCodes GRIB library](#31-eccodes-grib-library)
    - [3.2 SYNOP observations from NetCDF](#32-synop-observations-from-netcdf)
    - [3.3 AIREP feedback file analysis](#33-airep-feedback-file-analysis)
    - [3.4 GPU access in practice](#34-gpu-access-in-practice)
- [Lecture 4 - Basics of Artificial Intelligence and Machine Learning](#lecture-4---basics-of-artificial-intelligence-and-machine-learning)
    - [4.1 Core AI and ML concepts](#41-core-ai-and-ml-concepts)
    - [4.2 Torch tensors](#42-torch-tensors)
    - [4.3 Data handling](#43-data-handling)
    - [4.4 PyTorch fundamentals: model, loss, optimiser](#44-pytorch-fundamentals-model-loss-optimiser)
    - [4.5 Simple neural network training](#45-simple-neural-network-training)
    - [4.6 Gradients and decision boundaries](#46-gradients-and-decision-boundaries)
- [Lecture 5 - Neural Network Architectures](#lecture-5---neural-network-architectures)
    - [5.1 Feed-forward networks](#51-feed-forward-networks)
    - [5.2 Graph neural networks](#52-graph-neural-networks)
    - [5.3 Convolutional neural networks for function classification](#53-convolutional-neural-networks-for-function-classification)
    - [5.4 LSTM-based anomaly detection in sensor data](#54-lstm-based-anomaly-detection-in-sensor-data)
- [Lecture 6 - Large Language Models](#lecture-6---large-language-models)
    - [6.1 Transformers as sequence-to-sequence models](#61-transformers-as-sequence-to-sequence-models)
    - [6.2 Implementing and training a simple transformer-based LLM](#62-implementing-and-training-a-simple-transformer-based-llm)
    - [6.3 Installing and using local LLMs](#63-installing-and-using-local-llms)
- [Lecture 7 - Retrieval-Augmented Generation (RAG)](#lecture-7---retrieval-augmented-generation-rag)
    - [7.1 Document preparation](#71-document-preparation)
    - [7.2 Embedding generation](#72-embedding-generation)
    - [7.3 Local and hosted LLMs](#73-local-and-hosted-llms)
    - [7.4 Vector databases, chunking and persistence](#74-vector-databases-chunking-and-persistence)
    - [7.5 End-to-end RAG pipelines](#75-end-to-end-rag-pipelines)
- [Lecture 8 - Multimodal Large Language Models](#lecture-8---multimodal-large-language-models)
    - [8.1 Fundamentals of multimodal LLMs](#81-fundamentals-of-multimodal-llms)
    - [8.2 Radar data access and interpretation](#82-radar-data-access-and-interpretation)
    - [8.3 Cloud-top height as a multimodal AI application](#83-cloud-top-height-as-a-multimodal-ai-application)
- [Lecture 9 - Diffusion and Flexible Graph Networks](#lecture-9---diffusion-and-flexible-graph-networks)
    - [9.1 Diffusion networks](#91-diffusion-networks)
    - [9.2 Flexible graph networks for sparse observations](#92-flexible-graph-networks-for-sparse-observations)
    - [9.3 Graph structure exploration](#93-graph-structure-exploration)
    - [9.4 PyTorch Lightning and PyTorch Geometric](#94-pytorch-lightning-and-pytorch-geometric)
- [Lecture 10 - Agents and Coding with LLMs](#lecture-10---agents-and-coding-with-llms)
    - [10.1 Automated coding with LLMs](#101-automated-coding-with-llms)
    - [10.2 Overview of agent frameworks](#102-overview-of-agent-frameworks)
    - [10.3 LangChain for code design and execution](#103-langchain-for-code-design-and-execution)
    - [10.4 LangGraph-based forecast assistant](#104-langgraph-based-forecast-assistant)
- [Lecture 11 - DAWID, LLMs and Feature Detection](#lecture-11---dawid-llms-and-feature-detection)
    - [11.1 DAWID frontend](#111-dawid-frontend)
    - [11.2 DAWID backend architecture](#112-dawid-backend-architecture)
    - [11.3 APIs, tasks and function integration](#113-apis-tasks-and-function-integration)
    - [11.4 AI-based feature detection for fronts](#114-ai-based-feature-detection-for-fronts)
- [Lecture 12 - MLflow](#lecture-12---mlflow)
    - [12.1 Experiment tracking and logging](#121-experiment-tracking-and-logging)
    - [12.2 Running an MLflow server](#122-running-an-mlflow-server)
    - [12.3 Advanced features and model management](#123-advanced-features-and-model-management)
- [Lecture 13 - MLOps](#lecture-13---mlops)
    - [13.1 Motivation and foundations](#131-motivation-and-foundations)
    - [13.2 Containerisation and reproducibility](#132-containerisation-and-reproducibility)
    - [13.3 DevOps practices in weather services](#133-devops-practices-in-weather-services)
- [Lecture 14 - CI/CD for ML Code](#lecture-14---cicd-for-ml-code)
    - [14.1 CI/CD concepts and motivation](#141-cicd-concepts-and-motivation)
    - [14.2 Tools and frameworks](#142-tools-and-frameworks)
    - [14.3 Testing with Pytest](#143-testing-with-pytest)
    - [14.4 Runners and cloud integration](#144-runners-and-cloud-integration)
    - [14.5 CI/CD for ICON, AICON and Anemoi](#145-cicd-for-icon-aicon-and-anemoi)
- [Lecture 15 - Anemoi: AI-Based Weather Modelling](#lecture-15---anemoi-ai-based-weather-modelling)
    - [15.1 YAML, Hydra and OmegaConf](#151-yaml-hydra-and-omegaconf)
    - [15.2 Anemoi framework overview](#152-anemoi-framework-overview)
    - [15.3 Zarr and ERA datasets](#153-zarr-and-era-datasets)
    - [15.4 Icosahedral graph construction](#154-icosahedral-graph-construction)
    - [15.5 Training and validation](#155-training-and-validation)
    - [15.6 End-to-end training pipelines](#156-end-to-end-training-pipelines)
- [Lecture 16 - The AI Transformation](#lecture-16---the-ai-transformation)
    - [16.1 From manual workflows to AI-assisted pipelines](#161-from-manual-workflows-to-ai-assisted-pipelines)
    - [16.2 Process restructuring and tool integration](#162-process-restructuring-and-tool-integration)
    - [16.3 Changing roles: guidance, supervision, validation, design](#163-changing-roles-guidance-supervision-validation-design)
    - [16.4 Faster iteration via automation and rapid prototyping](#164-faster-iteration-via-automation-and-rapid-prototyping)
    - [16.5 New skills: problem formulation, model-aware reasoning, critical assessment](#165-new-skills-problem-formulation-model-aware-reasoning-critical-assessment)
- [Lecture 17 - Model Emulation, AIFS, AICON and More](#lecture-17---model-emulation-aifs-aicon-and-more)
    - [17.1 AIFS: ECMWF flagship model](#171-aifs-ecmwf-flagship-model)
    - [17.2 AICON trained on ICON-DREAM](#172-aicon-trained-on-icon-dream)
    - [17.3 BRIS stretched-grid approach](#173-bris-stretched-grid-approach)
- [Lecture 18 - AI Data Assimilation](#lecture-18---ai-data-assimilation)
    - [18.1 Introduction to AI-based data assimilation](#181-introduction-to-ai-based-data-assimilation)
    - [18.2 Training approaches: AIDA and AI-VAR](#182-training-approaches-aida-and-ai-var)
    - [18.3 AI ensemble data assimilation](#183-ai-ensemble-data-assimilation)
- [Lecture 19 - AI and Physics](#lecture-19---ai-and-physics)
    - [19.1 Extracting governing equations](#191-extracting-governing-equations)
    - [19.2 Physics-informed neural networks](#192-physics-informed-neural-networks)
    - [19.3 Embedding conservation laws](#193-embedding-conservation-laws)
- [Lecture 20 - Learning from Observations Only](#lecture-20---learning-from-observations-only)
    - [20.1 Direct observation prediction](#201-direct-observation-prediction)
    - [20.2 ORIGEN iterative model and data assimilation learning](#202-origen-iterative-model-and-data-assimilation-learning)
    - [20.3 Interplay of human insight, modelling and machine learning](#203-interplay-of-human-insight-modelling-and-machine-learning)
- [Licence and copyright](#licence-and-copyright)

## Prerequisites

- Python 3.10 or higher (ideally 3.12)
- Git (for the course materials submodule)
- uv (for Python env and deps)

Provided by the virtual environment setup:

- Pip
- PyTorch
- NumPy
- Matplotlib
- Jupyterlab
- requests
- ecCodes

## Course Scope

- Internal ECMWF training on Python, machine learning and artificial intelligence
- Applications to weather, climate and environmental science
- Instructor: Roland Potthast, Director for Meteorological Modelling and Analysis, Deutscher Wetterdienst (DWD)
- Material: <https://github.com/eumetnet-e-ai/e-ai_ml2>

Course materials are included as a git submodule at `e-ai_ml2`. To fetch them:

```bash
git submodule update --init --recursive
```

Create and activate the virtual environment with `uv` (uses `pyproject.toml`):

```bash
uv venv
source .venv/bin/activate
uv sync
```

## Introduction

- Coding and science in the age of AI
- General coding rules and strategy
- Overview of five days: Python and AI

## Lecture 1 - Python Startup: Basics

- Installation, virtual environments, pip, imports
- Dependency management with `requirements.txt`
- NumPy fundamentals
- Plotting with Matplotlib
- Functions
- Python essentials

## Lecture 2 - Jupyter Notebooks, APIs and Servers

### 2.1 Jupyter notebooks

- Use in a venv; if `pip`-installing extra packages _within_ the notebook, use:

  ```python
  %pip install package-name
  ```

  to guarantee the correct environment, rather than:

  ```python
  !pip install package-name
  ```

  which uses the system `pip`.
- This:

  ```python
  import sys
  !{sys.executable} -m pip install package_name
  ```

  does the same less concisely.
- Remote notebooks:
  - On remote machine:

    ```bash
    mkdir test-remote-notebook
    cd test-remote-notebook
    python3 -m venv .venv
    source .venv/bin/activate
    python3 -m pip install --upgrade pip jupyterlab
    jupyter lab --no-browser --port=8888
    ```

  - Note the port actually used (might not be 8888)
  - If necessary note the token from the output, or check using either of:

    ```bash
    jupyter lab list
    jupyter server list
    ```

  - On local machine, set up SSH tunnel and open in browser:

    ```bash
    ssh -N -L 9001:localhost:8888 user@remote-host &
    open http://localhost:9001<?token=...>
    ```

- List magic commands:

  ```python
  %lsmagic
  ```

- Capture output of a cell (suppress display):

  ```python
  %%capture
  ```

- Auto-reload imported modules on change:

  ```python
  %load_ext autoreload
  %autoreload 2
  ```

  Set to 1 to reload only modules imported with `%aimport` (where `%aimport` is used to specify which modules to autoreload).
- Enable Mermaid diagrams (using using a `%%mermaid` cell magic):

  ```python
  %load_ext mermaid_magic
  ```

- Enable JS diagrammers (e.g. for plotting neural networks):

  ```python
  %load_ext nb_js_diagrammers
  ```

  (Mermaid but also Flowchart.js, D3, etc.) Use this for multiple diagram types including Mermaid (in which case `%%mermaid_magic` not needed).
- If using `%pip install -e` in a Jupyter notebook, you must restart the kernel afterwards.
  - Editable installs work by creating `.pth` files that add source paths to `sys.path`
  - Python only processes `.pth` files once at startup
  - A running kernel won't see new paths until restarted
  - Non-editable packages work immediately because they install directly into `site-packages/`, which is already in `sys.path`

### 2.2 APIs and API design

- APIs as a scaling principle
  - Systems can grow without rewrites
  - Shift complexity behind a stable boundary
- API requests using `requests`

### 2.3 Fortran integration via `ctypes`

- Calling compiled code from Python
- `ctypes`: language binding in Python that can load C functions from shared libs or DLLs on the fly
- `pybind11` - modern C++ bindings

## Lecture 3 - ecCodes, GRIB, Open Data, NetCDF, Visualisation

- GRIB is message-based, not "one tidy array per file"; typically select messages by metadata keys
- Alternatives:
    - NetCDF (human readable, more widely used, tool support)
    - Zarr (chunked, cloud-native, parallel access; ML-friendly)
- GRIB advantages
    - Operational standard for weather data exchange
    - Encoding efficient still(?) unmatched

### 3.1 ecCodes GRIB library

- ecCodes: core library/tooling for decoding/encoding GRIB/BUFR
- In Python, use either:
  - [`eccodes-python`][eccodes-py] (low/mid-level bindings), or
  - higher-level wrappers (e.g. [`pygrib`][pygrib])
- Installation of `eccodes-python` via `pip install eccodes` includes ecCodes binary library
  - Supplied by `eccodeslib` package on Linux and MacOS
  - Means no external ecCodes binary library required
- Common practical pattern: load GRIB → map to something `xarray`-friendly (often via [`cfgrib`][cfgrib]) → plot/slice
- `cfgrib`: Python interface to map GRIB files to NetCDF Common Data Model following CF Convention using ecCodes
- A GRIB file contains many messages; you filter by keys (parameter, level, time, grid), then pull values
- The difference in general: NetCDF more "dataset-like"; GRIB more "bulletin/message-like"
- Alternatives
  - `xarray` with `cfgrib` engine:

    ```python
    import xarray as xr
    ds = xr.open_dataset('file.grib2',engine='cfgrib')
    ```

  - Use `cdo` to convert GRIB to NetCDF if needed:

    ```bash
    cdo -f nc copy input.grib output.nc
    ```

  - Will have to regrid anything not on a regular grid (e.g. native IFS data in reduced Gaussian or cubic octohedral) to convert to NetCDF
  - Soon `cfgrib` will be discontinued in favour of EarthKit:

    ```python
    import earthkit as ek
    ds = ek.data.from_source("file", "my_data.grib")
    xs = ds.to_xarray()

    # or equivalently:

    ds = xr.open_dataset('file.grib2', engine='earthkit')
    ```

![IFS mean sea-level pressure from GRIB](assets/images/grib_plot_with_eccodes_ifs_pressure.png "IFS mean sea-level pressure from GRIB")

_Figure: IFS mean sea-level pressure field plotted from a GRIB file using ecCodes._

![IFS 2m temperature from GRIB](assets/images/grib_plot_with_eccodes_ifs_t2m.png)

_Figure: IFS 2m temperature field loaded from GRIB and plotted via ecCodes._

![ICON 2m temperature (global interpolation)](assets/images/grib_plot_with_eccodes_icon_t2m_global_interp.png)

_Figure: ICON 2m temperature interpolated to a global grid._

![ICON 2m temperature (Germany interpolation)](assets/images/grib_plot_with_eccodes_icon_t2m_germany_interp.png)

_Figure: ICON 2m temperature interpolated over Germany._

### 3.2 SYNOP observations from NetCDF

- SYNOP: WMO code for weather-station observations (surface synoptic observations)
  - Typically at standard synoptic hours (often 00/06/12/18 UTC, sometimes more frequently depending on network)
  - Sent by DWD, fixed/mobile and staffed/automated stations (>10,000)
  - Temperature, pressure, visibility, etc
  - SYNOP (FM-12) for land stations; related surface report types include SHIP (FM-13) and BUOY (FM-18)
  - Operational exchange moving from alphanumeric SYNOP code towards BUFR (table-driven format)

![SYNOP temperature (EuroPP projection)](assets/images/synop_temp_EuroPP.png)

_Figure: SYNOP temperature observations in EuroPP projection._

![SYNOP temperature (geostationary projection)](assets/images/synop_temp_Geostationary.png)

_Figure: SYNOP temperature observations in a geostationary projection._

![SYNOP temperature (Mercator projection)](assets/images/synop_temp_Mercator.png)

_Figure: SYNOP temperature observations in Mercator projection._

![SYNOP temperature (Plate Carree projection)](assets/images/synop_temp_PlateCarree.png)

_Figure: SYNOP temperature observations in Plate Carree projection._

![SYNOP temperature (stereographic projection)](assets/images/synop_temp_Stereographic.png)

_Figure: SYNOP temperature observations in a stereographic projection._

![SYNOP temperature (Transverse Mercator projection)](assets/images/synop_temp_TransverseMercator.png)

_Figure: SYNOP temperature observations in Transverse Mercator projection._

### 3.3 AIREP feedback file analysis

- AIREP: aircraft reports
  - Weather observations from aircraft in flight
  - Majority of AIREPs report wind and temperature at selected intervals along the flight route
  - Sampling follows air traffic routes, highly inhomogeneous horizontal coverage
  - Some aircraft equipped with sensors for humidity/water vapour, turbulence, icing
- Feedback file
  - After assimilation step a feedback file is created
  - Contains all relevant information regarding use and impact of observations in the assimilation
  - Enables detailed diagnostic studies to be carried out on performance of assimilation and observing systems
  - Feedback files used as input to periodic offline bias correction updates

![AIREP observation sample plot](assets/images/airep.png)

_Figure: Example AIREP aircraft observations plotted from feedback data._

### 3.4 GPU access in practice

- Python backends
    - CUDA (NVIDIA)
    - MPS / Metal (Apple)
    - CPU fallback (always available)
- Development vs. production
    - Development: local machine, laptop with discrete GPU or Apple Silicon
    - Production: cloud VM with GPU, or on-prem HPC with GPU nodes
    - Code *must be portable across backends and environments*

## Lecture 4 - Basics of Artificial Intelligence and Machine Learning

### 4.1 Core AI and ML concepts

#### Learning a linear function

![ReLU activation function](assets/images/relu_function.png)

_Figure: ReLU activation function._

![Training loss curve, learning linear weights](assets/images/training_loss_learning_linear_weights.png)

_Figure: Training loss curve for learning linear weights._

![Evolution of linear model weights during training](assets/images/model_predictions_over_training.png)

_Figure: Evolution of linear model weights during training._

#### Learning a non-linear function

![Training loss curve, learning non-linear function](assets/images/training_loss_learning_nonlinear_weights.png)

_Figure: Training loss curve for learning non-linear function._

![Evolution of non-linear model weights during training](assets/images/model_predictions_over_training_nonlinear.png)

_Figure: Evolution of non-linear model weights during training._

### 4.2 Torch tensors

- Primarily an $n$-dimensional array (like NumPy’s `ndarray`) plus:
  - `dtype` (`float32`, `float64`, etc.)
  - device (CPU/GPU)
  - optional gradient tracking (`requires_grad=True`) - i.e. differentiable
  - library of vectorised ops, broadcasting, indexing, etc.
- Deep learning uses lots of multi-indexed quantities: batches × channels × height × width, sequences × features, ...
  - Calling them "tensors" convenient shorthand for "high-dimensional array"
- Treat `torch.Tensor` as an efficient array with automaticx differentiation
- "Gradient tracking" (autograd) means the tensor can participate in automatic differentiation
  - I.e. so PyTorch can compute derivatives of a scalar loss with respect to that tensor
- Create tensor with `requires_grad=True`, and PyTorch will then:
  - Record the operations applied to it (a computation graph),
  - Then (when you call `.backward()` on a scalar result, typically the loss) use chain rule to compute gradients, e.g. for tensor $x$:

    $$\dfrac{\partial}{\partial x} \mathrm{loss}$$

  - Gradients end up in `.grad` field of the tensors being optimised
- Leaf tensors are those created by the user (not results of operations)
  - Only leaf tensors with `requires_grad=True` will have their `.grad` populated during backpropagation
  - Intermediate tensors will only keep gradients if you call `.retain_grad()` on them

### 4.3 Data handling

- Training uses batches
- PyTorch's `DataLoader` provides:
    - Batching
    - Shuffling (optional but recommended)
    - Parallel loading (where Zarr comes in, with chunked data)
- Experience shows batches more efficient than single samples or full dataset
- "Features": ML terminology for input values
- "Labels": ML terminology for output/target values
- $N$ is number of samples in batch
- $d$ is number of features per sample
- $N \times d$ tensor for batch of $N$ samples, each with $d$ features
- For labels:
    - $N$-vector for regression (one target per sample)
    - $k$ is the number of labels for each output

### 4.4 PyTorch fundamentals: model, loss, optimiser

- Tensor shapes and broadcasting (most bugs are shape bugs)

- Autograd: what has gradients, when to `.detach()`, why `.zero_grad()` exists
- Gradient tracking typically off for inference/evaluation (saves memory/computation)
  - Use `with torch.no_grad():` context
- When you want a value but don’t want gradients to flow through it: `.detach()`
  - `x_detached = x.detach()`

- Training loop vocabulary: `nn.Module`, forward pass, loss, `optimiser.step()`

- `nn.Module`: base class for models and layers
  - Holds parameters (weights/biases) and allows composition of layers as Python attributes
  - Calling `model(x)` runs its `forward()`

- Model:

  $$\hat{y} = W_2 \sigma(W_1 x + b_1) + b_2$$

  where:

  - $W_1$, $b_1$, $W_2$, $b_2$ are parameters (weights and biases)
  - $\sigma$ is activation function
  - $x$ is input
  - $\hat{y}$ is prediction

- Forward pass: compute predictions from inputs, e.g. `y_pred = model(x)`
  - Builds autograd graph (if grads enabled)

- Loss: a scalar measuring error, e.g. `loss = criterion(y_pred, y_true)`
  - Training tries to minimise this

- Optimisers:
  - SGD: stochastic gradient descent
  - Adam: adaptive moment estimation (popular default choice)
  - Others: RMSProp, Adagrad, etc.

- `optimiser.step()`: updates model parameters using gradients
  - Gradients currently stored in each parameter’s `.grad` (computed by `loss.backward()`)
  - Uses e.g. SGD/Adam

![Non-linear function minimisation](assets/images/minimisation_visualisation.png)

_Figure: Visualisation of minimising a scalar non-linear function._

- Device handling: CPU vs GPU (`.to(device)`), and `dtype` basics

- Debug habits: print shapes, check loss decreasing, overfit a tiny batch


### 4.5 Simple neural network training

- Training neural networks is "adjust parameters to reduce loss"
- Autograd gives the gradients needed for optimisers

- Typical minimal loop order for training:
  - `optimiser.zero_grad()` (clear old grads as PyTorch accumulates them by default)
  - `y_pred = model(x)` - forward pass, get predictions from inputs (each iteration typically using unique batch of inputs)
  - `loss = criterion(y_pred, y)` - compute scalar loss (error in predictions `y_pred` vs true targets `y`)
  - `loss.backward()` - backpropagation (compute gradients of loss w.r.t. parameters via backpropagation)
  - `optimiser.step()` - learning step (update parameters, i.e. weights/biases, in-place)

### 4.6 Gradients and decision boundaries

- Decision boundaries
  - In classification tasks, decision boundaries separate different classes in the input space
  - Set of input points where the model is equally likely to assign to multiple classes
  - Separates regions of the input space that the model assigns to different labels
- Binary classification: if model outputs score $f(x)$ and predicts class 1 when $f(x)>0$, then decision boundary is $f(x)=0$
- Linear models (perceptron/logistic regression/linear SVM): decision boundary is a hyperplane (straight line in 2D, plane in 3D)
- Non-linear models (neural networks with hidden layers): decision boundaries complex, non-linear surfaces
  - Neural networks: composing nonlinearities lets them form curved, complex boundaries (often piecewise linear)
- Multi-class (softmax)
  - Boundaries are where top two class scores tie, e.g.

    $$s_i(x) = s_j(x)$$

  - Full space partitioned into regions for each class

- Decision boundary interpretation:
  - Far from boundary → model usually more confident
  - Near boundary → small input changes can flip prediction (often where errors cluster)
  - Overly complex/simple boundaries sign of over/under-fitting
  - Plot decision boundaries in 2D by evaluating model on a grid and colouring by predicted class

![Decision boundary labels](assets/images/decision_boundary_labels.png)

_Figure: Example decision boundary labels for a binary classification task._

![Decision boundary and normalised gradients](assets/images/points_classified_with_gradients.png)

_Figure: Decision boundary and normalised gradient field for a binary classification task._

## Lecture 5 - Neural Network Architectures

- Activation function: non-linear function applied to a layer’s output (usually after a linear transform)
  - What lets neural networks model non-linear relationships
  - Without activations, a stack of linear layers is still just one linear function

- Typical pattern in neural network layer:

  $$h = \sigma(Wx + b)$$

  - $W$: weight matrix
  - $b$: bias vector
  - $\sigma$: activation function (e.g. ReLU, sigmoid, tanh)
  - $x$: input vector
  - $h$: output vector
  - $Wx + b$: linear transformation
  - $\sigma(...)$: non-linear activation

- Common activation functions:
  - ReLU: $\mathrm{ReLU}(z) = \max(0, z)$ - common default, simple and fast
  - Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$ - output between 0 and 1; used for binary classification
  - Tanh: $\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ - output between -1 and 1; zero-centered
  - Softmax: converts vector to probability distributions; used in multi-class classification
  - Leaky ReLU, ELU, GELU: variants of ReLU to mitigate "dying ReLU" problem; smoother gradients, with small negative slope

- Rule of thumb:
  - Use ReLU or its variants for hidden layers
  - For output layer, task-dependent:
    - Linear for regression output
    - Sigmoid for binary classification output
    - Softmax for multi-class classification output
  - Experiment with different activations if training is unstable or performance poor

- Network structure defines the inductive framework
  - Learning is constrained by connectivity

- CNN - convolution $K \star x$
- GNN - sparse matrix

### 5.1 Feed-forward networks

- Data flows strictly from input to output without loops (no recurrence) - DAG
- No memory (i.e. no state carried between inputs)
- E.g. multi-layer perceptron (MLP), CNN, transformer
- Stacks of linear layers and non-linear activations
- Works on fixed-size feature vectors
- Strong for tabular features and simple classification, regression, function approximation
- Affine transformations followed by non-linear activations
- Each added layer add to the expressive power (i.e. model's ability to approximate complex functions)
- Model's capacity is determined by number of layers and units per layer
  - Number of parameters grows with depth and width
  - Network depth (number of layers)
  - Width (units per layer)
- Risk of overfitting with too much capacity relative to data
- Shallow / wide networks can approximate any function (universal approximation theorem)
- Deep / narrow networks can learn hierarchical features more efficiently

![Deep neural network fit](assets/images/deep_nn_results.png)

_Figure: Example deep neural network fit on sample data._

![Shallow vs deep network comparison](assets/images/shallow_vs_deep.png)

_Figure: Comparison of shallow and deep network decision boundaries._

![Shallow vs deep training loss](assets/images/shallow_vs_deep_loss.png)

_Figure: Training loss curves for shallow vs deep networks._

![Shallow vs deep gradient flow](assets/images/shallow_vs_deep_gradients.png)

_Figure: Gradient magnitudes across layers for shallow vs deep networks._

### 5.2 Graph neural networks

- Designed for data that lives on a graph (set of nodes connected by edges)
  - Data points are not independent (e.g. spatial grids, social networks, molecules)
- Good for irregular meshes (e.g. icosahedral grids), sparse observations, and networks
- Graph: $G = (V, E)$ with nodes $V$ and edges $E$ (nodes are entites, edges are relationships)
- Node data: each node has features/attributes, $x_i$ for node $i$
  - May be phyusical states, e.g. temperature, pressure at grid point
- Labels $y_i$
- Aggregate information from neighbours
- Message-passing framework: nodes send/receive messages to/from neighbours, update states:
  - Each node $i$ has a vector of features, $h_i$
  - Each node gathers info from neighbours, $j \in \mathcal{N}(i)$
  - Aggregation step: $m_i = \mathrm{AGGREGATE}(\{h_j : j \in \mathcal{N}(i)\})$
  - Update step: $h_i' = \mathrm{UPDATE}(h_i, m_i)$
- Stacking multiple graph layers lets info propagate further
- Applications in weather/climate:
  - Irregular meshes: e.g. icosahedral/healpix-like grids or unstructured meshes don’t suit standard 2D convolutions
  - Spherical geometry: graph connectivity can represent neighbours on the sphere without pole issues
  - Sparse observations: stations/aircraft/sensors form naturally irregular networks; can treat stations as nodes and connect by proximity
  - Physical structure: can encode known relationships via edges (adjacency, distance, flow direction)

![GNN graph illustration](assets/images/gnn_graph.png)

_Figure: Example graph topology used for GNN message passing._

![GNN graph connectivity](assets/images/gnn_graph_connectivity.png)

_Figure: Example graph connectivity structure for neighborhood definition._

![GNN training loss curve](assets/images/gnn_loss_curve.png)

_Figure: Training loss curve for a sample GNN run._

![GNN test result 1](assets/images/gnn_test_1.png)

_Figure: GNN test output example 1._

![GNN test result 2](assets/images/gnn_test_2.png)

_Figure: GNN test output example 2._

- Variants:
  - GCN (Graph Convolutional Network):
  - GraphSAGE
  - GAT (Graph Attention Network)
  - MPNN (Message Passing Neural Network)
  - Equivariant GNNs (e.g. Tensor Field Networks)

- Design considerations:
  - How you build the graph: k-nearest neighbours, radius graph, or mesh connectivity
  - Edge features: distance, relative position, direction (these often improve performance)
  - Aggregation: mean/sum vs attention
  - Depth: too deep can cause "over-smoothing" (node representations become too similar)
  - Normalisation and residuals: often needed for stability

- Contrasts with CNNs
  - CNN: fixed local neighbourhood on regular grid with shared kernels
  - GNN: neighbourhood is whatever edges you define; weight sharing over edges/messages rather than grid shifts

### 5.3 Convolutional neural networks for function classification

- Type of feed-forward NN designed for grid-like data (images, spatial fields) with spatial structure
- Key idea is to learn local patterns and reuse the same pattern-detectors across the whole field
- Use convolutions (shared local filters (kernels)), e.g. 3x3 or 5x5, sliding over input
- Same weights (filters) applied at every spatial location → translation invariance
- Activation functions (e.g. ReLU/GELU) after convolutions introduce non-linearity
- Best known for images, but also used for gridded geophysical fields.
- "Function classification" to classify functions as objects, rather than (say) classifying images
  - "Function" here is something like:
    - 1D function $f(x)$ sampled on a grid (vector)
    - 2D field $f(x,y)$ sampled on a grid (array)
    possibly with multiple channels (e.g. several variables, levels, time slices)
  - CNN used to learn shape/pattern features of sampled function (local gradients, peaks, oscillations, edges, smooth vs noisy behaviour, etc.) and output a class label, for example:
    - “smooth” vs “oscillatory”
    - “single peak” vs “multi-peak”
    - “has a discontinuity/jump” vs “continuous”
    - “front-like structure present” vs “not present”
    - different regimes

![CNN test predictions](assets/images/cnn_test_predictions.png)

_Figure: Example CNN test predictions on function-classification inputs._

### 5.4 LSTM-based anomaly detection in sensor data

- LSTM: Long Short-Term Memory network
  - Type of recurrent neural network (RNN) designed to handle sequential data (time series, text, sensor streams)
  - Learns long-term dependencies
  - Avoids vanishing/exploding gradient problems of vanilla RNNs
- How LSTM works:
  - Reads input sequence one timestep at a time
  - At each timestep, maintains internal cell state (long-term memory that the LSTM is trying to learn)
  - Also maintains hidden state (short-term memory) - output at each timestep used for predictions
  - Basic RNN repeatedly applies same transformation to combination of current input and previous hidden state
  - This repeatedly overwrites hidden state
  - Conversely LSTM has gates to control what info to keep, forget, and output
    - Forget gate: decides what info to discard from cell state
    - Input gate: decides what new info to add to cell state
    - Output gate: decides what to output as hidden state
  - So memory update is roughly:

    $$C_t = f_t \cdot C_{t-1} + i_t \cdot \tilde{C}_t$$

    where $C_t$ is cell state at time $t$, $f_t$ is forget gate, $i_t$ is input gate, and $\tilde{C}_t$ is candidate new info
    and:

    $$h_t = o_t \cdot \tanh(C_t)$$

    where $h_t$ is hidden state, $o_t$ is output gate, $\tanh$ is hyperbolic tangent activation function
- LSTM anomaly detection treats sensor stream as time series and uses LSTM to learn normal temporal behaviour

![LSTM anomaly detection](assets/images/lstm_anomaly_detection.png)

_Figure: LSTM-based anomaly detection on sensor time series data._

![LSTM anomaly detection samples](assets/images/lstm_anomaly_detection_samples.png)

_Figure: Sample anomaly detection outputs highlighting detected events._

## Lecture 6 - Large Language Models

- LLMs unify many NLP tasks (text generation, summarisation, translation, Q&A)
- Previously separate models for each task in traditional NLP
- Key idea: language as a sequence modelling problem
- For:

  $$(x_1, x_2, \ldots, x_n \to (y_1, y_2, \ldots, y_n)$$

  each step predicts a probability distribution:

  $$p(y_t | x_{1:n}, y_{1:t-1})$$

### 6.1 Transformers as sequence-to-sequence models

A Transformer block is essentially just two things stacked together:

1. Self-attention (a mechanism that mixes information between words)
1. Feed-forward network (the mechanism that processes each word individually)

#### Embeddings

- Tokens converted to indexes via vocabulary, mapped to embeddings:

  $$i \to e_i \in \mathbb{R}^d$$

  for token index $i$ and embedding dimensionality $d$.
- Gives an embedding matris:

  $$E \in \mathbb{R}^{V \times d}$$

  where $V$ is vocabulary size.
- PyTorch `nn.Embedding` initialises with random noise and learns from scratch
  - Simple lookup table (a matrix of weights) that is trainable
  - It has $V$ rows, $d$ columns.

![Embedding structure](assets/images/embeddings_structure.png)

_Figure: Structure of an embedding matrix. Each row in the plot represents one token; prior to training the data is initialised to random noise._

In this training corpus:

```python
training_data = [
    (["we", "are"], "hungry"),
    (["we", "are"], "tired"),
    (["we", "are"], "happy"),
    (["we", "are"], "sad"),
    (["we", "go"],  "home"),
    (["we", "go"],  "Berlin"),
]
```

"happy", "sad", "tired" appear in the same context (after "are"), and a model can learn that they are interchangeable. They will end up clustered together in the vector space, away from words
like "Berlin" or "home". We build a continuous bag of words model, with text fragments (e.g., "we are") as input, and the task of predicting the missing word (e.g., "happy"), to train the
embedding layer:

```python
# Continuous bag of words model
class SimpleCBOW(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.linear = nn.Linear(d_model, vocab_size)
```

Note:

- `nn.Embedding` is trained only when a word is used as an _input_
- `nn.Linear` is trained when a word is used as a _target_
- In the training data `(["we", "are"], "happy")`, the word "happy" is only ever a target
- This means its vector in the embedding is still random noise
- Its "learned representation" lives in the weights of the linear layer

We can visualise the weights given a simple 2D representation ($d$ = 2):

![Learned embeddings after training](assets/images/learned_word_embeddings_2d.png)

_Figure: Learned embeddings after training."

#### Positional embeddings

- Need to inject information about order into the vectors before they get averaged
- In the standard Transformer (Vaswani et al., 2017), this is done by mathematically calculating a specific pattern (sines and cosines) based on the position index (0, 1, 2...) and adding it
  to the word embedding
- Positional encodings added to embeddings to give token position info:

  $$x_i = e_i + p_i$$

  where $p_i$ is positional encoding for position $i$,

  $$P \in \mathbb{R}^{n \times d}$$

  with context length $n$
- Example positional encoding: sinusoidal functions of position:

  $$p_{i,2k} = \sin\left(\frac{i}{10000^{2k/d}}\right)$$

  $$p_{i,2k+1} = \cos\left(\frac{i}{10000^{2k/d}}\right)$$

  where $k$ is dimension index and $i$ is position index.

![Positional encoding matrix](assets/images/positional_encoding_matrix.png)

_Figure: Example positional encoding matrix for context length 100 and embedding dimension 128.
The $y$-Axis is token position $x$-Axis dimensions of the embedding
Low dimensions oscillate rapidly (+1, -1, +1, -1) to allows the model to distinguish immediate neighbors.
High dimensions change slowly to allow the model to understand long-range relationships._

![Positional encoding curves](assets/images/positional_encoding_curves.png)
_Figure: Example positional encoding curves for different embedding dimensions._

#### Attention

- Arguably impossible to understand how a transformer works without first grasping _attention_.
- A transformer without attention is a model that processes words in isolation.
- Core idea is parallel processing: how do you process a whole sentence at once but still understand that the first word relates to the last?

Consider a sequence of tokens. We have converted the tokens into integer indexes into the vocabulary, then into embeddings vectors:

$$ e_i $$

(where $i$ is the token index); and then encoded position, to give:

$$ x_i = e_i + p_i $$

Each token is a 1D vector over the $d$ dimensions of the embeddings space, where:

$$ k = 1, 2, ..., d $$

is the dimension index.

Next we calculate the attention:

$$ a_{i,j} $$

for each pair of tokens $i$ and $j$. Each token $x_i$ is projected into three different spaces:

1. Query
1. Key
1. Value

These spaces have $d_Q$, $d_K$ and $d_V$ dimensions, respectively. So the vector $x_i$ of $d$ dimensions in the embedding space becomes a vector $q_i$ of $d_Q$ dimensions in the "Query"
space, and so forth. Altogether there are four different active vector representations in four different subspaces for each token.

We use these different spaces to separate the vector's content from its function.

For example given the word "bank", the original embedding vector gives the word's general meaning (and position in the sequence). The projection into the query space encodes "what the token is
looking for"; for example that, as a noun, "bank" is looking for an adjective to describe it. The projection into the key space encodes "what the token can provide"; for example that, as a
noun, "bank" can provide a subject for a verb. The projection into the value space encodes "what information the token carries"; for example that "bank" carries information about finance. An
initial connection between two tokens in a sequence is therefore given by:

$$ s_{i,j} = q_i \cdot k_j $$

This is a raw attention score, or compatibility score, between token $i$ and token $j$.

Note that this provides a constraint that $d_Q = d_K$: in general (and here from now on) we refer only to $d_K$. The value space dimensionality $d_V$ can be different in theory; but in
practice it is usually set equal to $d_K$. Having all three space dimensions equal simplifies implementation and improves efficiency.

The scalar product is a measure of geometric alignment; if $q_i$ and $k_j$ point in similar directions, then the "answer" that $k_j$ provides is relevant to the "question" $q_i$ is asking, and
this will be reflected in the fact that the scalar product will be a large positive number.

For the whole sequence:

$$ S = QK^T $$

where $Q$ and $K$ stack the $q_i$ and $k_j$ vectors, respectively.

The results are scaled by $\sqrt{d_K}$ to avoid large dot products when $d_K$ is large. The scaled similarity $s_{i,j} / \sqrt{d_K}$ is known as a _logit_. For logits, higher means more
likely, but they are not probabilities (yet). Logits are _defined_ as inputs to the Softmax function.

The final step in calculating the attention is to normalise using the softmax function to give attention weights:

$$ a_{i,j} = \mathrm{softmax}\left(\frac{s_{i,j}}{\sqrt{d_K}}\right) = \frac{e^{s_{i,j}/\sqrt{d_K}}}{\sum_{m} e^{s_{i,m}/\sqrt{d_K}}} $$

These are now probabilities; for each $i$:

$$ \sum_{j} a_{i,j} = 1 $$

Overall:

$$ A = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_K}}\right) $$

The final output of the attention mechanism for token $i$ is a weighted sum of the value vectors $v_j$ for all tokens $j$ in the sequence:

$$ z_i = \sum_{j} a_{i,j} v_j $$

or in matrix form for the whole sequence:

$$ Z = AV $$

The output vector for token $i$ no longer represents just the original token, but a superposition of all tokens in the sequence, each weighted by how much attention token $i$ pays to it.

- Why use logits:
  - Training uses cross-entropy loss, which is numerically stable when
    computed from logits directly (PyTorch’s `CrossEntropyLoss` expects
    logits, not softmaxed probabilities)

$$ \mathcal{L} = - \sum{t=1}^n \log{p_t(y_t)} $$

- Logits can be scaled by temperature during sampling: divide logits by $T$ before softmax (higher $T$ = more random)

#### Multi-head attention

Attention allows a notion of similarity to be used to link tokens. However, words relate to each other in different ways:
syntactically (e.g. subject-verb agreement), semantically, coreferentially, positionally, etc.

Multi-head attention allows the expression of different types of relationships in parallel. For each head $h = 1, 2, \cdots, H$, we have separate projections into query, key, and value spaces,
$Q^{(h)}, K^{(h)}, V^{(h)}$ and ultimately $Z^{(h)}$.

These are concatenated (forming a matrix of size $N \times (H \cdot d_V)$) and projected back into the original embedding space of size $d$ using a learned weight matrix $W_O$:

$$ Z = \mathrm{Concat}(Z^{(1)}, Z^{(2)}, \ldots, Z^{(H)}) W_O $$

Typically, $d_V$ would be set to be $d/H$ to keep the dimensions consistent.

- Core model: transformer blocks with self-attention and feed-forward layers


- Transformer: a neural network architecture
  - Stack of blocks doing self-attention and MLP
  - Trained by predicting next tokens or sequence-to-sequence
  - Uses attention to model relationships across a whole sequence (or set) in parallel
  - Dominant for language
  - Also used for time series and some spatial problems (with adaptations)

### 6.2 Implementing and training a simple transformer-based LLM

Given a corpus of text:

1. Clean and preprocess the text (minimal normalisation (whitespace/newlines))
1. Tokenise the text into subword tokens (e.g. using Byte Pair Encoding (BPE) or Unigram)
1. Create a vocabulary mapping tokens to unique IDs
1. Make training sequences of fixed length (context length $T$, e.g. 128-2048 tokens) with corresponding target tokens (next token prediction)

   - For each chunk of $T$ tokens:
       - Input: tokens $[t_1, t_2, ..., t_T]$
       - Target: tokens $[t_2, t_3, ..., t_{T+1}]$

1. Define transformer model architecture:

   - Token embedding (embedding layer to convert token IDs to dense vectors)
   - Positional encoding to add token position info (sinusoidal or learned)
   - Stack of transformer blocks; each block:
       - Multi-head self-attention layera (masked so future tokens not seen)
       - Feed-forward MLP (two linear layers with ReLU/GELU activation in between)
       - Layer norm and residual connections in each sub-layer
   - Final linear layer to project to vocabulary size (logits for next token prediction)

1. Define loss function (cross-entropy between predicted logits and target tokens)
1. Training loop; per step:

   - Sample batch of input-target sequences
   - Forward pass through model to get logits
   - Compute `loss`
   - Backpropagate loss to compute gradients (`loss.backward()`)
   - Update model parameters with optimiser (e.g. Adam): `optimiser.step()`
   - Zero gradients: `optimiser.zero_grad()` (for next step)

1. Repeat for many epochs until convergence

- Optimisation tricks:
  - Optimiser: AdamW (Adam with weight decay)
  - Learning rate scheduling (warmup then cosine/linear decay)
  - Gradient clipping (optional, to stabilise training (i.e. avoid exploding gradients))
  - Regularisation: dropout in transformer layers
  - Mixed precision training (float16)
  - Large batch sizes with gradient accumulation

- Evaluation
  - Track training and (optionally) validation loss
  - Overfit small dataset to verify implementation

- Inference
  - Provide initial prompt tokens
  - Run model autoregressively to sample next tokens:
    - At each step, get logits for next token
    - Convert logits to next token via sampling (e.g. greedy, top-k, nucleus)
    - Append token to input and repeat for desired length

### 6.3 Installing and using local LLMs

- Local LLMs usually means: a model file and runtime (and often quantisation)


## Lecture 7 - Retrieval-Augmented Generation (RAG)

- RAG:
  - search
  - prompt assembly
- Concepts:
  - Chunking: splitting docs into retrievable pieces (size/overlap matters)
  - Embeddings: vector representations for similarity search
  - Vector database / index: store vectors + metadata, do nearest-neighbour retrieval
- Pipeline: prepare docs → embed → store → retrieve top-k → stuff into LLM prompt → generate answer
- Why RAG fails (bad chunks, wrong retrieval, missing metadata, prompt too long, stale index).

### 7.1 Document preparation



### 7.2 Embedding generation

Given a tokenised document:

$$ (w_1, w_2, \ldots, w_n) $$

we map to an embedding space, which captures the semantic meaning of text

$$ x_i = E(w_i) $$

usually using a transformer model.

After self-attention:

$$ (h_1, h_2, \ldots, h_n) = \mathrm{Transformer}(x_1, x_2, \ldots, x_n) $$

A chunk of text is typically:

$$ z = \frac{1}{n} \sum_{i=1}^n h_i $$

#### Summary

1. What gets embedded — what's the raw input, and what library/model turns text
   into vectors?
   > Document chunks, in this case short sentences, are what gets embedded. The
   > raw input is the plain text of the sentences. A pre-trained transformer
   > model - all-MiniLM-L6-v2 from Hugging Face - turns the text into vectors,
   > via the sentence_transformers package. The model emits one fixed-length
   > vector per input text regardless of how long the text is; it pools
   > genuinely the per-token vectors down to a single 384-dim vector. So
   > "sentence → vector" is 1-to-1, which is what makes a
   > NumPy-row-per-sentence store work.
2. The vector store — what structure holds the vectors, and what does "search"
   actually compute (what similarity metric)?
   > Each sentence is transformed into a vector, and in this example the
   > vectors are stored in a numpy array, one row per sentence and one column
   > per dimension of the embedding space. 'Search' computes cosine similarity
   > between the query vector and each sentence vector - the normalised dot
   > product of the two vectors, which is equivalent to the cosine of the angle
   > between them in the d-dimensional vector space. Once vectors are
   > L2-normalised, cosine similarity is the plain dot product. That
   > equivalence is the reason FAISS's `IndexFlatIP` (inner product) works in
   > notebook 5 — after normalising, the inner-product search gives cosine
   > ranking for free. If you ever build vectors yourself (or use a
   > model/encoder that doesn't normalise), you must normalise before
   > inner-product search, or the ranking wll be wrong. To enforce it:
   > `embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)`
   > (note `keepdims=True` so the divide broadcasts row-wise).
3. The query path — how is a query turned into the same kind of vector so it
   can be compared to the stored ones?
   > The query is transformed into a vector in the _same_ embedding space by
   > the _same_ transformer model. If the query went through a different model,
   > the geometry wouldn't be comparable and the dot products would be
   > meaningless.

### 7.3 Local and hosted LLMs



### 7.4 Vector databases, chunking and persistence

Each chunk $z_j$ can be stored in a vector database, which can be queried.
Similarity between a query $z_q$ and a stored chunk is:

$$ \mathrm{sim}(z_q, z_j) = \frac{z_q \cdot z_j}{\lVert z_q \rVert \lVert z_j \rVert} $$

$$ z_j \in \mathbb{R}^d $$

where $d$ is the embedding dimension (e.g. $d = 384$).

For $N$ chunks:

$$ Z = \begin{bmatrix} z_1^\top \\ z_2^\top \\ \vdots \\ z_N^\top \end{bmatrix} \in \mathbb{R}^{N \times d} $$

each row corresponding to one chunk.

#### Interpreting similarity scores

Because vectors are normalised:

- Score ≈ 1.0: very similar meaning
- Score ≈ 0.7: related topic
- Score < 0.4: weak relation

Exact values depend on:

- chunk size
- wording
- abstraction level

The relative ranking matters more than the absolute numbers.

#### Why FAISS?

- Brute-force similarity search compares a query vector against all stored vectors:
  - Cost: $O(N \cdot d)$ per query
  - Too slow for large libraries

- FAISS (Facebook AI Similarity Search) provides:
  - Fast nearest-neighbour search
  - Optimised C++ backend
  - Exact or approximate algorithms
  - CPU and GPU support

See [Debugging a FAISS segfault caused by dual OpenMP runtimes on macOS](https://www.msleigh.io/blog/2026/06/14/debugging-a-faiss-segfault-caused-by-dual-openmp-runtimes-on-macos/) for a gotcha.

### 7.5 End-to-end RAG pipelines

This step requires an LLM to receive as its prompt the query along with the context from the retrieval step (the text chunks judged most similar to the query), and to generate an answer.

This example uses Ollama. Install:

```bash
brew install ollama
```

and start the server:

```bash
ollama serve
```

and list the available models:

```bash
ollama list
```

Pull an appropriate model with:

```bash
ollama pull <model>
```

#### Context assembly

- Loop over the retrieved results in ranked order, and format each chunk into a
  labelled block that the LLM can read and cite; e.g. the chunk text preceded
  by a header line with the filename, start and end lines, and similarity score
- Enforce a character budget (e.g. 12k,but depending on the model's context
  window) and stop adding chunks once exceeded
- Contruct prompt; two parts:
  - System prompt: instruct model to answer strictly from provided context, say
    if the context is insufficient, end with a "sources" section listing the
    filename
  - User prompt: assembled context block followed by query

#### Ollama call

```python
ollama.chat(
    model=...,
    messages=[<systems>, <user>],
)

return resp["message", "content"]
```

## Lecture 8 - Multimodal Large Language Models

### 8.1 Fundamentals of multimodal LLMs

- Multimodal models still runs Transformer-like core
- Turns non-text inputs into something the core can process
- Modality encoder
  - Converts input like image into sequence of vectors (often called image tokens or visual embeddings)
  - Commonly a Vision Transformer (ViT) or similar
- LLM backbone
  - Transformer that does language modelling and reasoning over combined sequence
- Fusion mechanism (how modalities meet) typical patterns:
  - Cross-attention: LLM attends to visual embeddings while generating text
  - Early fusion: visual "tokens" inserted into token stream alongside text
  - Adapter/projection layers: map image-encoder features into LLM’s embedding space
- Most trained with some mix of:
  - Image–text alignment: learn that an image and its caption match
  - Image captioning/visual question answering: generate text conditioned on the image
  - Instruction tuning: follow multimodal prompts (e.g. describe, compare, extract, reason about)
- Some models also trained to generate images/audio, but many understanding-only (input multimodal → output text)
- "Understanding" in practice
  - Model doesn’t see pixels directly; sees features extracted by the encoder
  - Can answer questions by combining:
    - Recognition (what’s in the image/signal),
    - Retrieval from learned priors (general world knowledge),
    - Reasoning over what’s provided.

### 8.2 Radar data access and interpretation



### 8.3 Cloud-top height as a multimodal AI application



## Lecture 9 - Diffusion and Flexible Graph Networks

- Classical supervised learning; learn $f(x) = y$, i.e. $ x \to y$ mapping

  ```text
  Input x  →  Model  →  Single output ŷ
  ```

  - One correct answer per input
  - No concept of uncertainty
- Distribution learning: learn $P(y|x)$ instead of $f(x) = y$

  ```text
  Input x  →  Model  →  Distribution over outputs P(ŷ|x)  →  Sample ŷ₁, ŷ₂, ŷ₃, ...
  ```

  - Many possible outputs per input
  - Model uncertainty in outputs

![Learning a 1D distribution](assets/images/1d_distribution_sampling.png)

### 9.1 Diffusion networks

- Models that learn how to turn noise into structure
- Ggenerate data by reversing a gradual noising process
- Two phases:
  - Forward: progressively add Gaussian noise to data over many steps until pure noise
  - Reverse: learn to denoise step-by-step, recovering data
- Forward process is a Markov chain with fixed noise schedule
  - I.e. noise added at each step is fixed not learned
- Reverse process is learned with a neural network (often U-Net or transformer)
- Applications: image/video/audio generation, molecule design
- One-step sampling not enough in high-dim spaces

### 9.2 Flexible graph networks for sparse observations

- Flexible/dynamic GNNs extend to handle evolving or learnable graph structure
- Latent graph: fixed but not explicit, learned during training
- Dynamic graph: graph structure changes over time or per input

### 9.3 Graph structure exploration



### 9.4 PyTorch Lightning and PyTorch Geometric

- What they are (training scaffolding; graph NN utilities)

- PyTorch Lightnin: framework on top of PyTorch that structures/automates the training plumbing
  - I.e. training loops, logging hooks, checkpoints
  - While keeping model code in PyTorch
  - Helps with engineering features: mixed precision, multi-GPU/distributed training, etc.

- PyTorch Geometric (PyG)
  - PyTorch-based library to build and train GNNs for graph/irregular structured data
  - Provides standard graph layers, data structures, loaders, and utilities to work with graph data
  - Aimed at irregular inputs such as graphs (and related structures)

## Lecture 10 - Agents and Coding with LLMs

### 10.1 Automated coding with LLMs



### 10.2 Overview of agent frameworks



### 10.3 LangChain for code design and execution



### 10.4 LangGraph-based forecast assistant



## Lecture 11 - DAWID, LLMs and Feature Detection

- Natural-language expert interface/system developed by DWD for intuitive access to AI applications

### 11.1 DAWID frontend



### 11.2 DAWID backend architecture



### 11.3 APIs, tasks and function integration



### 11.4 AI-based feature detection for fronts



## Lecture 12 - MLflow

### 12.1 Experiment tracking and logging

- MLflow Tracking: logging params/metrics/artefacts and viewing runs in the UI
- MLflow terms: run, experiment, artefact, model registry

### 12.2 Running an MLflow server



### 12.3 Advanced features and model management



## Lecture 13 - MLOps



### 13.1 Motivation and foundations

- Make ML systems:
  - Repeatable
  - Testable
  - Deployable
  - Maintainable
  for operational use
- 'Classical' DevOps  vs. MLOps:
  - Code fully defines behaviour -> behaviour emerges from data
  - Deterministic output -> probabilistic/statistical outputs
  - Changes explicit/deliberate -> models degrade as distributions drift/behaviour changes even when code does not
  - Focus on code -> data, models, config, environment
  - End product operational -> full model lifecycle operational
- Many elements of MLOps already in NWP development cycles
- Need to be able to:
  - Reproduce a result (same code, data, config, environment)
  - Compare experiments and avoid mystery improvements
  - Ship a model reliably (packaging, dependencies, interfaces)
  - Monitor performance and know when it degrades
- Need to manage:
  - Data pipelines and preprocessing
  - Training and evaluation workflows
  - Model versioning and metadata
  - Deployment
  - Monitoring
  - Rollback
- Considerations:
  - Version control
  - Data/versioning: which dataset snapshot produced which model (hashes, dataset IDs, immutable artefacts)
  - Environment management: pinned dependencies, often containers
  - Experiment tracking: log metrics/params/artefacts (e.g. MLflow) so runs comparable
  - Training pipelines: scripted, parameterised training (not ad-hoc notebooks), with deterministic seeds where possible
    - Automated
  - CI
  - Model packaging: clear serveable artefact (weights, preprocessing, metadata) and a stable interface
  - Deployment: batch or service; CPU/GPU scheduling; rollback strategy
    - CD
  - Monitoring: data drift, model drift, latency, error rates, alerting and retraining triggers
  - Governance: documentation, approvals, audit trail

- Checklist:
  - Freeze experiment into runnable package
    - E.g. move notebook logic into `train.py`, `infer.py`, `evaluate.py`, with clear entrypoint commands
  - Make configuration a first-class artefact: use YAML/Hydra (or equivalent), log the fully resolved config for every run
  - Ensure traceability: record code revision, config, data identifiers, metrics, and produced artefacts (e.g. via MLflow)
  - Pin runtime environment: lock dependencies; record CUDA/cuDNN/driver assumptions; containerise where feasible
  - Apply data discipline:
    - Immutable dataset snapshots/IDs
    - Versioned preprocessing
    - Explicit validation of units, grids, calendars, and conventions at I/O boundaries
  - Build evaluation ops will trust
    - Compare to operational baselines
    - Report skill by regime/season/region
    - Include reliability/uncertainty where relevant.
  - Design inference for integration:
    - Stable input/output schemas
    - Batch-friendly execution (chunking, streaming I/O, restartability)
    - Strong sanity checks (ranges, NaNs, missing timesteps)
  - Add CI/CD:
    - Unit tests for transforms and I/O
    - End-to-end smoke run for training and inference
    - Static checks (formatting, linting, optional typing)
  - Operational safeguards
    - Versioned model artefacts with metadata
    - Shadow/canary runs before impact
    - Explicit rollback to previous artefacts

### 13.2 Containerisation and reproducibility

- GPU stack is part of environment:
  - Model results and correctness can depend on the exact CUDA toolkit, cuDNN, NCCL, and driver/runtime combination
  - Containerise user-space libraries, but document required host driver range and test on target GPU nodes
- Determinism not guaranteed by default:
  - Many GPU kernels non-deterministic (atomic ops, algorithm choices)
  - For bitwise repeatability, set seeds and enable deterministic modes (with a performance cost) and record that choice
- Library versions change numerics:
  - PyTorch, BLAS/MKL, cuDNN, and compiler flags can alter floating-point behaviour
  - Pin versions and record in artefact metadata
- Inference vs training environments can diverge
  - Training images often need compilers/build tools, while inference should be slim and stable
  - Common to use multi-stage build: "builder/training" and "runtime/inference"
- Data and model artefacts as important as code
  - Containers don’t solve data drift
  - Make datasets addressable (hash/ID)
  - Bake small test fixtures into repo
  - Store trained weights plus preprocessing code/config as versioned artefacts
- Reproducible preprocessing:
  - ML pipelines often include stochastic augmentation, shuffling, and windowing
  - Log augmentation parameters, random seeds, and dataset split definitions
  - Consider saving exact index lists for train/val/test
- Hardware-sensitive performance paths
  - Mixed precision, TF32, and specific GPU architectures can change speed and sometimes accuracy
  - Record settings like AMP on/off, TF32 allowed, matmul precision, batch size
- Distributed training adds more moving parts
  - Multi-GPU/multi-node runs depend on NCCL versions, network fabric, launcher settings
  - Containerise training stack and keep launch scripts/config alongside code
- Security and provenance:
  - Build from pinned base images
  - Minimise what’s inside
  - Scan images
  - Tag images immutably (digest) so "the container" is a specific artefact, not a moving label

### 13.3 DevOps practices in weather services



## Lecture 14 - CI/CD for ML Code

### 14.1 CI/CD concepts and motivation



### 14.2 Tools and frameworks



### 14.3 Testing with Pytest



### 14.4 Runners and cloud integration



### 14.5 CI/CD for ICON, AICON and Anemoi



## Lecture 15 - Anemoi: AI-Based Weather Modelling

### 15.1 YAML, Hydra and OmegaConf

- Hydra/OmegaConf: hierarchical YAML configs, composition, and CLI overrides
- Very common in research-to-prod ML
- Hydra patterns: `python train.py model=... optimiser.lr=...`

- OmegaConf:
  - Python library for hierarchical YAML configuration
  - With merging/composition from multiple sources (files, CLI overrides, environment variables)
  - Supports structured configs / runtime type safety (useful for keeping ML configs sane as they grow)
  - Often used underneath Hydra (Hydra builds the composition/override workflow; OmegaConf holds the config object)

### 15.2 Anemoi framework overview



### 15.3 Zarr and ERA datasets

- Zarr is chunked for parallel access
    - Designed for object storage / cloud native

### 15.4 Icosahedral graph construction



### 15.5 Training and validation



### 15.6 End-to-end training pipelines



## Lecture 16 - The AI Transformation

### 16.1 From manual workflows to AI-assisted pipelines



### 16.2 Process restructuring and tool integration



### 16.3 Changing roles: guidance, supervision, validation, design



### 16.4 Faster iteration via automation and rapid prototyping



### 16.5 New skills: problem formulation, model-aware reasoning, critical assessment



## Lecture 17 - Model Emulation, AIFS, AICON and More

### 17.1 AIFS: ECMWF flagship model



### 17.2 AICON trained on ICON-DREAM



### 17.3 BRIS stretched-grid approach



## Lecture 18 - AI Data Assimilation

### 18.1 Introduction to AI-based data assimilation



### 18.2 Training approaches: AIDA and AI-VAR

- AI-VAR - using variational DA ideas inside an ML pipeline
  - Learns the variational DA solver with a neural networka
  - Training uses the variational cost function as (or inside) the loss
  - Same cost function $J(x)$ - NN approximates the iterative minimisation of $J(x)$ in classical variational DA
  - AI equivalent to 3D-Var, 4D-Var or EnVar (variational DA family; distinct from EnKF methods and particle filter methods)
  - No need for TL/AD of the model

- AIDA - AI data assimilation
  - Named DWD effort/framework: “building a general framework for AI-based data assimilation → AIDA”
  - I.e. a specific project line growing out of DWD's AI-Var work

### 18.3 AI ensemble data assimilation

- AI particle filters

## Lecture 19 - AI and Physics

### 19.1 Extracting governing equations



### 19.2 Physics-informed neural networks



### 19.3 Embedding conservation laws



## Lecture 20 - Learning from Observations Only

### 20.1 Direct observation prediction



### 20.2 ORIGEN iterative model and data assimilation learning



### 20.3 Interplay of human insight, modelling and machine learning


## Licence and copyright

Original course material © Roland Potthast and contributors, 2025–2026. [Creative Commons Attribution 4.0 International][cc-by]
![CC](https://mirrors.creativecommons.org/presskit/icons/cc.svg)
![BY](https://mirrors.creativecommons.org/presskit/icons/by.svg)

Additional material © 2026 by M Sleigh is licensed under [Creative Commons Attribution 4.0 International][cc-by]
![CC](https://mirrors.creativecommons.org/presskit/icons/cc.svg)
![BY](https://mirrors.creativecommons.org/presskit/icons/by.svg)

[cc-by]: https://creativecommons.org/licenses/by/4.0/
[eccodes-py]: https://github.com/ecmwf/eccodes-python
[pygrib]: https://jswhit.github.io/pygrib/
[cfgrib]: https://github.com/ecmwf/cfgrib
[ci-badge]: https://github.com/msleigh/ml-ai-weather-climate-training/actions/workflows/ci.yml/badge.svg
[ci-link]: https://github.com/msleigh/ml-ai-weather-climate-training/actions/workflows/ci.yml
