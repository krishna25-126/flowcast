# Day 2 cleaning report

## Traffic — before vs after

| Metric | Before | After |
|---|---|---|
| Rows | 178468 | 176701 |
| Duplicate keys | 1767 | 0 |
| Invalid volume (neg) | 239 | — |
| Invalid speed (>200) | 236 | — |
| Invalid occupancy (>100) | 229 | — |
| Null volume | 4587 | 0 |
| Null speed | 4579 | 0 |
| Null occupancy | 4573 | 0 |
| Blank congestion | — | 0 |

## Weather

Canonical labels after mapping (4): Clear, Cloudy, Fog, Rain
