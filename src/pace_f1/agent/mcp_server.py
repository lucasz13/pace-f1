"""MCP server exposing the review tools (D-91), for Claude Code, Claude Desktop or any MCP client.

    python -m pace_f1.agent.mcp_server                       # any race, post-race mode
    python -m pace_f1.agent.mcp_server --year 2024 --round 18 # pinned to one race (agent runs)

Every tool call builds a `tools.Session`, so the same gates hold as in Python:
the race result opens only after the race's verdicts are locked, and a pinned
live session refuses laps after its current lap. Requires the `agent` extra
(`mcp` 2.x).
"""

from __future__ import annotations

import argparse

from pace_f1.agent import tools

INSTRUCTIONS = ("Tools for reviewing real Formula 1 in-race strategy calls. Grades come from a race "
                "simulator and are locked: explain them, never change them; use expert_note to send a case "
                "to a human. Judge each call on what was known at the start of its lap.")


def build_server(mode: str = "post_race", year: int | None = None, rnd: int | None = None,
                 max_lap: int | None = None):
    from mcp.server.mcpserver import MCPServer

    app = MCPServer("pace-f1", instructions=INSTRUCTIONS)

    def session(y: int, r: int) -> tools.Session:
        if year is not None and (y, r) != (year, rnd):
            raise tools.FutureAccess(f"this server is pinned to {year} round {rnd}")
        return tools.Session(y, r, mode, max_lap)

    @app.tool()
    def list_decisions(year: int, round: int, driver: str | None = None) -> dict:
        """List a race's reviewed decision points with their locked grades and episodes."""
        return tools.list_decisions(session(year, round), driver)

    @app.tool()
    def get_decision(year: int, round: int, driver: str, lap: int, incident: bool = False) -> dict:
        """What the pit wall knew at the start of a lap: fact sheet and structured state."""
        return tools.get_decision(session(year, round), driver, lap, incident)

    @app.tool()
    def simulate(year: int, round: int, driver: str, lap: int, incident: bool = False) -> dict:
        """The locked verdict for a call and the simulator's evidence: model versions, options, wear, rejoin."""
        return tools.simulate(session(year, round), driver, lap, incident)

    @app.tool()
    def tyre_inventory(year: int, round: int, driver: str, lap: int) -> dict:
        """New tyre sets left at the start of a lap, and where the count comes from."""
        return tools.tyre_inventory(session(year, round), driver, lap)

    @app.tool()
    def circuit_card(year: int, round: int) -> dict:
        """What earlier seasons say about the circuit: passing threshold, safety-car and VSC rates, stop cost, usual strategies."""
        return tools.circuit_card(session(year, round))

    @app.tool()
    def race_timeline(year: int, round: int, until_lap: int) -> dict:
        """Pit stops, race-control messages and the running order before a lap."""
        return tools.race_timeline(session(year, round), until_lap)

    @app.tool()
    def outcome(year: int, round: int, driver: str) -> dict:
        """The race result for a driver. Post-race only, and only once the race's verdicts are locked."""
        return tools.outcome(session(year, round), driver)

    @app.tool()
    def expert_note(year: int, round: int, driver: str, lap: int, reason: str, incident: bool = False) -> dict:
        """Send a case to the human expert with a written reason. The locked grade does not change."""
        return tools.expert_note(session(year, round), driver, lap, reason, incident)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="post_race", choices=tools.MODES)
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--max-lap", type=int, default=None)
    a = ap.parse_args()
    if (a.year is None) != (a.round is None):
        ap.error("pin both --year and --round, or neither")
    build_server(a.mode, a.year, a.round, a.max_lap).run()


if __name__ == "__main__":
    main()
