---
name: diypets-creator
description: "Use this skill when a user wants to create, rig, animate or control a desktop mascot pet from SVG through the DIYPets MCP server."
risk: safe
source: "https://github.com/smresponsibilities/diypets"
---

# DIYPets Creator

## Overview

DIYPets is a native Rust desktop mascot engine for Windows, macOS and Linux (MIT licensed, https://github.com/smresponsibilities/diypets). This skill teaches an agent to create a custom pet from an inline SVG or a local SVG path, auto-rig its named parts (body, legs, face, tail and similar groups), spawn it on the desktop, and control it through the DIYPets MCP server.

The MCP server exposes seven tools: `create_pet_from_svg`, `react_pet`, `say`, `drop_ball`, `spawn_pet`, `set_follow_cursor` and `list_herd`.

## When to Use This Skill

- Use when a user asks for a custom desktop pet or mascot, drawn as SVG.
- Use when a pet should react to coding or agent lifecycle events.
- Use when managing a herd of existing DIYPets on the desktop.

## Requirements

- The native `diypets` binary must be installed. Install with one of:
  - Windows: `winget install --id smresponsibilities.diypets --exact --source winget`
  - Windows with Scoop: `scoop install diypets`
  - macOS or Linux with Homebrew: `brew install smresponsibilities/diypets/diypets`
  - From source: `cargo install diypets --locked`
- The MCP server runs over stdio: command `diypets`, args `["mcp"]`.
- Platform limitation: the headless stdio bridge can initialise and list tools without a display, but visible pets and reactions require the desktop app to be running on Windows, macOS or Linux.

## How It Works

1. Confirm the `diypets` binary is installed (`diypets --version`). If it is missing, give the user the install command for their platform and stop.
2. Configure the MCP server in the agent client:

```json
{
  "mcpServers": {
    "diypets": {
      "command": "diypets",
      "args": ["mcp"]
    }
  }
}
```

3. Design the pet as SVG with named groups for riggable parts, for example `id="body"`, `id="leg-front"`, `id="face"`, `id="tail"`.
4. Call `create_pet_from_svg` with the SVG content or path and a pet name. DIYPets auto-rigs the named parts.
5. Call `spawn_pet` to place the pet on the desktop, then use `react_pet`, `say`, `drop_ball` and `set_follow_cursor` to control it. Use `list_herd` to see existing pets before creating duplicates.

## Examples

### Example 1: Create a pet from SVG

Input: "Make me a small orange cat desktop pet."

Steps: draw a simple cat SVG with named body, leg, face and tail groups, call `create_pet_from_svg` with that SVG and the name `orange-cat`, then call `spawn_pet`. Report the pet name and that the desktop app must be running for it to be visible.

### Example 2: React to a finished task

Input: "When the build passes, make the pet celebrate."

Steps: on build success, call `react_pet` with a celebratory reaction and `say` with a short message such as "Build passed".

## Best Practices

- Do: check `list_herd` before creating a pet with a name that may already exist.
- Do: keep SVG parts in named groups so auto-rigging can animate them.
- Do: tell the user when the desktop app is not running, instead of claiming a pet is visible.
- Don't: claim reactions were seen on screen when only the headless bridge responded.
- Don't: invent install packages; use only the winget, Scoop, Homebrew or Cargo routes above.

## Troubleshooting

**Problem:** MCP tools are listed but no pet appears.
**Solution:** Start the DIYPets desktop app; visible rendering requires it.

**Problem:** `diypets` command not found.
**Solution:** Install the native binary with the platform command in Requirements, then restart the agent client so it picks up the MCP server.
