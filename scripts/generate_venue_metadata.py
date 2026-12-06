#!/usr/bin/env python
"""Generate venue_metadata.csv for FDCO Premier League data."""
import pandas as pd
from pathlib import Path

team_to_stadium = {
    'Arsenal': 'Emirates Stadium',
    'Aston Villa': 'Villa Park',
    'Bournemouth': 'Vitality Stadium',
    'Brentford': 'Brentford Community Stadium',
    'Brighton': 'Amex Stadium',
    'Burnley': 'Turf Moor',
    'Chelsea': 'Stamford Bridge',
    'Crystal Palace': 'Selhurst Park',
    'Everton': 'Goodison Park',
    'Fulham': 'Craven Cottage',
    'Leeds': 'Elland Road',
    'Leicester': 'King Power Stadium',
    'Liverpool': 'Anfield',
    'Luton': 'Kenilworth Road',
    'Man City': 'Etihad Stadium',
    'Man United': 'Old Trafford',
    'Newcastle': "St James' Park",
    "Nott'm Forest": 'City Ground',
    'Sheffield United': 'Bramall Lane',
    'Southampton': "St Mary's Stadium",
    'Tottenham': 'Tottenham Hotspur Stadium',
    'West Ham': 'London Stadium',
    'Wolves': 'Molineux Stadium',
}

def generate_venue_metadata(csv_path: Path, output_path: Path) -> None:
    df = pd.read_csv(csv_path, dtype={"Date": "string", "Time": "string"})
    rows: list[dict[str, str]] = []
    for idx, row in df.iterrows():
        home_team = row.get('HomeTeam')
        stadium = team_to_stadium.get(home_team) if isinstance(home_team, str) else None
        if stadium is None:
            raise ValueError(f"Unknown team: {home_team}")
        source_id = f"{csv_path.name}:{idx}"
        rows.append({
            'source_id': source_id,
            'venue_name': stadium,
            'venue_country': 'England',
            'venue_timezone': 'Europe/London',
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)
    print(f"Generated {len(rows)} venue entries to {output_path}")

if __name__ == "__main__":
    raw_dir = Path("data/raw/football-data-co-uk")
    out_path = Path("data/venue_metadata.csv")

    # Generate for both seasons
    all_rows: list[dict[str, str]] = []
    for season_file in ["premier-league_2223.csv", "premier-league_2324.csv"]:
        df = pd.read_csv(raw_dir / season_file)
        for idx, row in df.iterrows():
            home_team = row.get('HomeTeam')
            stadium = team_to_stadium.get(home_team) if isinstance(home_team, str) else None
            if stadium is None:
                raise ValueError(f"Unknown team: {home_team}")
            source_id = f"{season_file}:{idx}"
            all_rows.append({
                'source_id': source_id,
                'venue_name': stadium,
                'venue_country': 'England',
                'venue_timezone': 'Europe/London',
            })

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(out_path, index=False)
    print(f"Generated {len(all_rows)} venue entries to {out_path}")