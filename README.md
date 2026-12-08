# TriageCare · ANN build

An emergency department triage system. Reception registers patients and books appointments, nurses record vitals, and an **artificial neural network**, checked by clinical safety rules, decides how urgently each patient needs a doctor. The queue, ward beds and doctor assignments update from there.

Built with FastAPI, SQLAlchemy, a neural network written from scratch in NumPy (backpropagation, optimisers, BatchNorm, dropout, early stopping) and server-rendered HTML with HTMX.

This is the **ANN version** of TriageCare. The website, database, safety rules and routing are the same as the classical machine learning version ([End-to-End-Medical-Triage-Assistant](https://github.com/samadbaloch2005/End-to-End-Medical-Triage-Assistant), which used Logistic Regression, Naive Bayes, SVM and Random Forest). Here the risk model is a multi-layer perceptron, and the training compares several network architectures and optimisers.

![Overview](docs/screenshots/overview.png)

> **Teaching project.** The network is trained on synthetic data. Don't use it for real patients.

---

## What it does

| Role | Can do |
|---|---|
| **Receptionist** | Register and search patients, book appointments, check patients in, register walk-ins |
| **Nurse** | Everything reception can, plus triage: enter vitals, see the risk live, send to the queue |
| **Doctor** | See their own patients, pick up the next patient, change priority with a reason, reassign ward or doctor, close a visit |
| **Admin** | All of the above, plus staff accounts and the model performance page |

**Patient flow**

```
Register patient ─► Arrival (walk-in, ambulance or checked-in appointment)
                 ─► Triage: vitals ─► neural network + safety rules ─► Low / Medium / High
                 ─► Ward + specialty + on-duty doctor recommended
                 ─► Queue (highest risk first, then longest wait)
                 ─► Doctor starts treatment ─► Discharged / admitted / referred
```

Every step is written to a timeline on the visit, so you can see who did what and when.

**Highlights**

- **Live risk preview.** The triage form re-scores the patient as the nurse types, before anything is saved.
- **Explainable.** Each assessment shows which vitals pushed the risk up or down.
- **Safety first.** Clinical red flags (SpO₂ below 88%, systolic BP below 90, GCS 8 or less and others) can raise the network's tier but never lower it.
- **Target times.** High = 10 min, Medium = 30 min, Low = 2 h. Patients past their target are highlighted in the queue.
- **Live queue.** Refreshes every 15 seconds without reloading the page.
- **Ward board.** Bed occupancy per ward. When the preferred ward is full, routing falls back to the next suitable one.
- **REST API** with interactive docs at `/docs`.

| Triage | Queue |
|---|---|
| ![Triage](docs/screenshots/triage.png) | ![Queue](docs/screenshots/queue.png) |
| **Visit** | **Model** |
| ![Visit](docs/screenshots/visit.png) | ![Model](docs/screenshots/model.png) |

---

## Getting started

You need **Python 3.10 or newer** and Git.

```bash
git clone https://github.com/muzamilmagsi50-cpu/triage-system-ann-build.git
cd triage-system-ann-build

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m triagecare.cli setup     # creates the database, trains the network, adds demo data
uvicorn triagecare.main:app --reload
```

Open <http://localhost:8000> and sign in with one of the demo accounts. They're also one-click buttons on the login page.

| Username | Role | Password |
|---|---|---|
| `admin` | Admin | `triage123` |
| `reception` | Receptionist | `triage123` |
| `nurse` | Nurse | `triage123` |
| `dr.hamid` | Doctor, Emergency Medicine | `triage123` |
| `dr.usman` | Doctor, Cardiology | `triage123` |

Shortcut after the first setup: `python scripts/run.py` (Windows: `.venv\Scripts\python scripts/run.py`, macOS: `.venv/bin/python scripts/run.py`). It runs `setup` if the model or database is missing, picks a free port if 8000 is taken, and opens the browser. In VS Code the same thing is **Terminal → Run Task → Run TriageCare**.


`setup` is safe to run again. It won't re-seed a database that already has users. To start fresh, delete `triagecare.db` and run it again.

### Useful commands

```bash
python -m triagecare.cli train          # retrain the neural networks (about 30 s)
python -m triagecare.cli migrate        # apply database migrations
python -m triagecare.cli create-admin sana "Sana Iqbal"
python -m pytest                        # run the tests
python -m src.train                     # training on its own, with full output
```

Settings come from environment variables or a `.env` file. See [`.env.example`](.env.example).

---

## The neural network

Training lives in `src/` and runs with `python -m src.train`. The network itself is in `src/nn.py`: about 600 lines of NumPy with no deep learning framework, so every part of the learning mechanism can be read and tested.

### How the network learns

| Part | What it does | Where |
|---|---|---|
| **Layers** | `Dense` (He init for ReLU-family, Xavier for tanh), `BatchNorm`, inverted `Dropout`, activations ReLU / LeakyReLU / ELU / tanh | `src/nn.py` |
| **Output + loss** | Softmax over Low / Medium / High with cross-entropy loss, optional class weights and label smoothing | `cross_entropy()` |
| **Backpropagation** | Each layer has its own `backward()` that returns the gradient for the layer below and stores its weight gradients. A test checks every gradient against a finite-difference estimate. | `tests/test_nn.py` |
| **Optimisers** | SGD (momentum, Nesterov), RMSprop, Adam, AdamW (decoupled weight decay), all with bias-free weight decay and gradient-norm clipping | `SGD`, `RMSprop`, `Adam`, `AdamW` |
| **LR schedules** | constant, step decay, cosine annealing, reduce-on-plateau | `LRSchedule` |
| **Training loop** | Shuffled mini-batches, a stratified validation split, early stopping that restores the best epoch's weights, per-epoch loss history | `ANNClassifier.fit()` |

`ANNClassifier` follows the scikit-learn estimator interface, so the network fits into the same pipeline, cross-validation and calibration tools as the ML version.

### Training pipeline

1. **Data.** 3,000 synthetic ED patients (`data/generate_dataset.py`) with 11 features: age, sex, comorbidity, heart rate, respiratory rate, systolic BP, SpO₂, temperature, glucose, GCS and pain. Some BP and glucose values are missing on purpose.
2. **Split first.** 20% is held out before anything is fitted.
3. **One pipeline.** Imputation → scaling / one-hot encoding → SMOTE → neural network, built with `imblearn`. SMOTE runs inside the pipeline, so cross-validation never scores on oversampled rows. The saved pipeline takes raw values, which means the web app never repeats preprocessing.
4. **Network and optimiser selection.** Five networks are compared with 5-fold stratified CV on ROC-AUC:

   | Candidate | Architecture | Optimiser |
   |---|---|---|
   | Softmax Perceptron | no hidden layer (baseline) | plain SGD |
   | Shallow MLP | 32, ReLU | SGD + Nesterov momentum, step decay |
   | Deep MLP | 64 → 32, tanh, dropout 0.1 | RMSprop, reduce-on-plateau |
   | Deep MLP | 128 → 64 → 32, ReLU, BatchNorm, dropout 0.2 | Adam, reduce-on-plateau |
   | Deep MLP | 128 → 64 → 32, LeakyReLU, BatchNorm, dropout 0.3, label smoothing | AdamW + cosine annealing |

5. **Calibration.** The winner is wrapped in `CalibratedClassifierCV` (sigmoid), fitted on real, non-oversampled folds.
6. **Decision threshold.** Missing a High-risk patient is the expensive mistake. A lower threshold for High is chosen on out-of-fold training predictions to reach 85% High recall.
7. **Explanations.** For each feature, the patient's value is swapped with a healthy reference value, in both directions, and the change in expected risk is measured. This is model-agnostic, so it explains the network directly. See `src/explain.py`.

Cross-validation results (your numbers may differ slightly):

| Network · optimiser | CV ROC-AUC | Macro F1 | Epochs (early stopping) |
|---|---|---|---|
| **Deep MLP · RMSprop** (selected) | **0.885** | 0.720 | ~125 |
| Deep MLP · AdamW + cosine | 0.881 | 0.727 | ~117 |
| Deep MLP · Adam | 0.878 | 0.715 | ~95 |
| Shallow MLP · SGD + Nesterov | 0.867 | 0.706 | ~50 |
| Softmax Perceptron · SGD | 0.830 | 0.634 | ~71 |

Hold-out set, selected network:

| | ROC-AUC | Macro F1 | High-risk recall |
|---|---|---|---|
| Deep MLP, argmax | 0.886 | 0.720 | 71% |
| Deep MLP, with High threshold | 0.886 | 0.652 | **81%** |

Every network with hidden layers beats the single-layer perceptron, because the hidden layers can learn non-linear patterns in the vitals. On 3,000 tabular rows the networks end up close to the Random Forest from the ML version (0.907 ROC-AUC). The admin **Triage model** page shows the comparison, the confusion matrix, the learning curve of the selected network, the validation loss of every optimiser per epoch, and the layer-by-layer architecture.

---

## Architecture

```
triagecare/
  main.py            app factory, middleware, error pages
  config.py          settings (env vars / .env)
  db.py, models.py   SQLAlchemy engine and tables
  schemas.py         Pydantic validation for forms and the API
  deps.py            current user, role checks, CSRF
  security.py        password hashing (PBKDF2), tokens
  services/
    triage.py        model loading, safety rules, ward/doctor routing
    queue.py         queue ordering, dashboard numbers
  routers/           one file per area: auth, patients, appointments, visits, queue, admin, api
  templates/         Jinja2 pages and HTMX partials (files starting with _)
  static/            CSS, a little JS, vendored HTMX and Chart.js
  seed.py, cli.py    demo data and project commands
src/                 ANN: network + optimisers (nn.py), preprocessing, training, policy, explanations
migrations/          Alembic database migrations
tests/               pytest: gradient checks, optimisers, rules, model, auth, end-to-end flows
```

**Database tables:** `users`, `patients`, `appointments`, `visits`, `triage_assessments`, `visit_events`, `wards`. A visit can have several assessments if the patient is re-triaged. The latest one sets the visit's priority.

**Why server-rendered HTML + HTMX instead of React?** One language, one deployable, no build step, and the pages still update in place (live search, live queue, live triage preview). The JSON API exists alongside it for anything else that wants the data.

**Security:** sessions are signed cookies (`SameSite=Lax`, `Secure` in production), every form POST is CSRF-checked, passwords are hashed with PBKDF2-SHA256, and each route declares the roles allowed to use it.

### API

Sign in through the website, then open `/docs`. Main endpoints:

| Method | Path | |
|---|---|---|
| `GET` | `/api/v1/health` | Status, and whether the model is loaded |
| `POST` | `/api/v1/predict` | Score vitals without saving (nurse/doctor) |
| `GET` | `/api/v1/queue` | Current queue in priority order |
| `GET` | `/api/v1/wards` | Bed occupancy |
| `GET` | `/api/v1/patients?q=` | Search patients |

---

## Deployment

### Docker (app + PostgreSQL)

```bash
docker compose up --build
```

Then open <http://localhost:8000>. The image trains the network at build time and seeds demo data on first start.

### Render + Neon (free hosting that stays up)

The website runs on Render and the data lives in a Neon Postgres database. Both are free, and Neon's free database doesn't expire (Render's does, after 30 days).

1. **Database.** On [neon.tech](https://neon.tech), create a project (pick the region closest to your Render region, e.g. AWS Singapore or Frankfurt). Copy the connection string from **Connect**. It looks like `postgresql://user:password@ep-xxxx.aws.neon.tech/neondb?sslmode=require`.
2. **Website.** On [render.com](https://render.com): **New → Blueprint**, pick this repo, and paste the Neon connection string when it asks for `DATABASE_URL`. Click **Apply**.
3. Wait for the first build (5–10 minutes). The app is then live at `https://triagecare-ann-xxxx.onrender.com`. On first start it creates the tables and the demo accounts.

After that, every push to `main` redeploys automatically. Database migrations run on each start, and existing data is kept.

Notes:
- Free Render services sleep after 15 minutes of inactivity. The first request after that takes about a minute.
- `SEED_DEMO` and `DEMO_MODE` are on in `render.yaml`, so anyone with the URL can sign in with the demo accounts. Don't enter real patient data. For a private deployment, set both to `"false"` in the Render dashboard and create an admin from the Render **Shell**: `python -m triagecare.cli create-admin yourname "Your Name"`.
- Never commit the Neon connection string. It only goes in the Render dashboard (or your local `.env`).

---

## Working on it as a team

- Branch off `main` for each change (`feature/appointment-reminders`), then open a pull request.
- GitHub Actions runs the tests on every PR (`.github/workflows/ci.yml`).
- After changing `models.py`, create a migration: `alembic revision --autogenerate -m "what changed"`, check the generated file, and commit it.
- Don't commit `.env`, `*.db` or the trained network. They're in `.gitignore` and `setup` rebuilds them.

## Team

- Samad Ahmed ([samadbaloch2005](https://github.com/samadbaloch2005))
- Haider ([haideraleeee](https://github.com/haideraleeee))
- Muzammil Magsi
