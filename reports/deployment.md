\# FlowCast deployment record



\- \*\*Live URL:\*\* https://flowcast-0.streamlit.app/

\- \*\*Platform:\*\* Streamlit Community Cloud

\- \*\*Repo:\*\* https://github.com/krishna25-126/flowcast

\- \*\*Main file:\*\* `dashboard/app.py`

\- \*\*Deployed:\*\* 2026-12-04

\- \*\*Status:\*\* All 9 views functional, reads pre-computed artefacts (no model retraining on page load)



\## Redeploy policy



The app is connected to the `main` branch of the GitHub repo. Any push to

`main` triggers an automatic rebuild (\~2 minutes). No manual deploy step

is required.



\## Known caching behaviour



Streamlit's `@st.cache\_data` caches each report read once per session.

If a report is regenerated after the first read, the browser must be

reloaded (or the cache cleared) to pick up the change. This is documented

in `dashboard/README.md`.



