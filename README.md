# Retail advertising planner

A small Streamlit demo for choosing a campaign purpose and budget, then ranking advertising platforms from historical results. Audience characteristics are optional refinements. The app uses the included campaign CSV and recalculates all results inside the selected data scope.

## Setup and run

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. (Optional) Create and activate a virtual environment.
4. Install the packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Publish with Streamlit Community Cloud

The app is structured for Community Cloud: `app.py`, `requirements.txt`, and the CSV are at the repository root. Community Cloud deploys from GitHub.

1. Put `app.py`, `requirements.txt`, `README.md`, and `tech_advertising_campaigns_dataset.csv` in a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and create an app from that repository.
3. Choose the branch and set the main file to `app.py`.
4. Set app visibility in the Community Cloud sharing settings.

The CSV is included with the source so the deployed app can read it. A public repository makes the source and CSV visible to anyone; Community Cloud also supports private repositories and restricted app access when configured with the required GitHub permissions. See Streamlit's [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [sharing guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

The app reads `tech_advertising_campaigns_dataset.csv` from this folder. The included CSV is an unchanged copy of the supplied source file.

The standalone HTML preview in `outputs/` is for local review. Community Cloud runs `app.py` directly.

## Data and method notes

- The source CSV has 10,000 campaigns and 41 fields. The app uses the original campaign, audience, platform, spend, conversion, and revenue fields directly.
- The notebook's saved K=5 cluster table reports cluster 2 as the highest-ROAS group (12.15×; 2,482 campaigns) and cluster 0 as the lowest (3.36×; 3,010 campaigns). The CSV's totals match the notebook's saved baseline: $43,455,661.79 spend, 655,688 conversions, and $284,157,706.47 revenue.
- The notebook does not include a serialized fitted encoder or K-Means model. The app reproduces the notebook's one-hot encoding of `target_audience_age`, `target_audience_gender`, `audience_interest_category`, `income_bracket`, and `purchase_intent_score`, then fits K-Means with `n_clusters=5`, `random_state=42`, and `n_init=10`. Cluster IDs are labels from that fit; profiles are ranked by measured ROAS. The E-commerce-only view fits a new encoder and cluster model on E-commerce rows only, so those results never reuse the all-industry clusters.
- The notebook's conversion-model workflow is not shipped as a reusable model artifact. Platform and audience scenario values are estimates based on historical conversions and revenue per dollar in the selected scope and filters. They are not predictions from the notebook's linear-regression model.
- Platforms are ranked by the user's selected success measure: ROAS, CPA, or conversions per dollar. The budget view compares the historical platform mix with an estimate for spending the entered budget on the selected platform. Audience options are separately ranked for that platform.
- Platform and audience groups with fewer than 30 campaigns are marked as small samples. Historical associations do not prove causation, budget shifts can change performance, and ROAS is revenue divided by ad spend—not profit.
