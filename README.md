# 🏬 ShopIQ — Mall Customer Intelligence

> Upload your customer CSV and get plain-English segment insights —  
> who your shoppers are, what drives them, and exactly what your mall should do differently.

Powered by **K-Means clustering** with automatic optimal-k selection via the Silhouette method.  
Results are served through a web interface at `http://localhost:5000`.

---

## Features

- **Auto-segmentation** — tests k=2 to k=10, picks the statistically best number of clusters
- **Named segments** — VIP Shoppers 👑, Trend Chasers 🔥, Careful Spenders 💼, and more
- **Actionable insights** — per-segment risks, opportunities, and recommended strategies
- **Customer lookup** — classify any individual by age, income, and spending score
- **CSV export** — download the full dataset with segment labels attached
- **Terminal pipeline** — detailed step-by-step ML output printed to stdout

---

## Project Structure

```
shopiq/
├── app.py          # Flask backend — ML pipeline + API routes
├── index.html      # Frontend — single-page web interface
├── requirements.txt
└── README.md
```

---

## Requirements

- Python 3.8 or higher
- pip

---

## Setup & Run

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/shopiq.git
cd shopiq
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

You should see:

```
  🏬  ShopIQ — Mall Customer Intelligence
  Open → http://localhost:5000
```

### 5. Open in your browser

Go to **http://localhost:5000**, upload a CSV, and click **Analyse Customers**.

---

## Input Format

Upload a `.csv`, `.xlsx`, or `.xls` file with these three columns (case-insensitive):

| Column                   | Description                                    |
| ------------------------ | ---------------------------------------------- |
| `Age`                    | Shopper age in years                           |
| `Annual Income (k$)`     | Annual income in thousands of USD              |
| `Spending Score (1-100)` | Mall-assigned score from 1 (low) to 100 (high) |

Extra columns are ignored. Minimum 6 rows required.

**Sample dataset:** [Kaggle — Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

---

## API Endpoints

| Method | Route      | Description                                           |
| ------ | ---------- | ----------------------------------------------------- |
| `GET`  | `/`        | Serves the web UI                                     |
| `GET`  | `/health`  | Health check → `{"ok": true}`                         |
| `POST` | `/analyze` | Upload file, run ML pipeline, return segments         |
| `POST` | `/predict` | Classify one customer `{"age", "income", "spending"}` |
| `GET`  | `/export`  | Download segmented customer list as base64 CSV        |

---

## How the ML Pipeline Works

| Step           | What happens                                                 |
| -------------- | ------------------------------------------------------------ |
| 1. Load        | Reads CSV/Excel, validates columns, drops nulls              |
| 2. Standardise | `StandardScaler` scales features to mean=0, std=1            |
| 3. PCA         | Reduces to 2D for visualisation (clustering uses full 3D)    |
| 4. Auto k      | Tests k=2–10, selects k with highest Silhouette Score        |
| 5. K-Means     | Fits final model with chosen k                               |
| 6. Label       | Assigns segment names using income/spending quadrant logic   |
| 7. Metrics     | Reports Silhouette, Davies-Bouldin, Calinski-Harabasz scores |

---

## Customer Segments

| Segment                | Profile                                                   |
| ---------------------- | --------------------------------------------------------- |
| 👑 VIP Shoppers        | High income, high spending — your highest-value customers |
| 💼 Careful Spenders    | High income, low spending — need trust before they commit |
| 🔥 Trend Chasers       | Low income, high spending — impulse, FOMO-driven          |
| 🛒 Occasional Visitors | Low income, low spending — come for essentials only       |
| 💎 High-Value Regulars | Mid-tier earners with premium habits                      |
| 🌱 Emerging Spenders   | Young with low income now, high lifetime value            |
| ⚖️ Balanced Regulars   | Middle-ground, family-oriented, reliable revenue          |

---

## Troubleshooting

**Port 5000 already in use**

```bash
# macOS / Linux
lsof -i :5000

# Windows
netstat -ano | findstr :5000
```

**`Missing columns` error** — check that your file has `Age`, `Annual Income (k$)`, and `Spending Score (1-100)` as headers. Spacing and capitalisation are handled automatically.

**`Need at least 6 rows` error** — the Silhouette method requires a minimum of 6 customer records.

---
