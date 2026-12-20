pathmind for Windows — quick start
==================================

pathmind is a local file search engine. It indexes your personal folders and
lets you find files by name or meaning, with full Arabic (RTL) support. Nothing
leaves your computer.

REQUIREMENTS
  Windows 10 / 11, 64-bit. The Microsoft Edge WebView2 runtime is required for
  the search window and is already installed on Windows 10 (April 2021 or
  newer) and Windows 11. No other dependencies — no Go, no PowerShell, no
  installer.

GETTING STARTED
  1. Keep this folder together (pathmind.exe, pathmind-cli.exe and the models\
     folder must stay side by side). You can move or copy the whole folder
     anywhere, e.g. into your Documents or a USB drive.

  2. Double-click  pathmind.exe.
     - A small magnifying-glass icon appears in the Windows notification area
       (the system tray, near the clock). You may need to click the "^" arrow
       to see it.
     - The first time it runs, pathmind quietly indexes your Desktop,
       Documents, Downloads, Pictures, Videos, Music, Public and Templates
       folders (plus files on your Desktop root). This can take a minute or
       two; the tray tooltip shows progress. After that it keeps watching your
       Downloads folder for new files automatically.

SEARCHING
  - Press  Ctrl + Shift + P  anywhere (or choose "Open Search" from the tray
    icon) to open the search window.
  - Type what you are looking for. Results appear as you type.
  - Use Up / Down arrow keys to move, Enter to open the selected file with its
    default app, and Esc to close the window.
  - Arabic queries and file names work and are displayed right-to-left.

TRAY MENU (right-click or left-click the tray icon)
  - Open Search : show the search window (same as Ctrl + Shift + P)
  - Rescan      : re-index your personal folders
  - Quit        : close pathmind completely

OPTIONAL: COMMAND LINE
  pathmind-cli.exe is the classic command-line tool, for scripts or terminal
  users. Open Command Prompt or PowerShell in this folder and run, for example:

      pathmind-cli.exe scan
      pathmind-cli.exe search "invoice"
      pathmind-cli.exe watch
      pathmind-cli.exe tag  somefile.pdf  contract  "2026 lease"
      pathmind-cli.exe --help

WHERE THINGS ARE STORED
  - Index database:  %USERPROFILE%\.local\share\pathmind\pathmind.db
  - Search model:    the models\ folder next to pathmind.exe
  - You can point pathmind elsewhere with the PATHMIND_DB and
    PATHMIND_MODEL_DIR environment variables.

TROUBLESHOOTING
  - No tray icon?  Look in the hidden-icons overflow ("^") next to the clock.
  - Hotkey does nothing?  Another app may already use Ctrl + Shift + P. Quit
    pathmind and check, or rebuild with a different hotkey.
  - Search window is blank?  Make sure the WebView2 runtime is installed
    (Settings > Apps > Installed apps > "Microsoft Edge WebView2 Runtime").
  - Want to start over?  Quit pathmind, delete the database file mentioned
    above, and run pathmind.exe again.
