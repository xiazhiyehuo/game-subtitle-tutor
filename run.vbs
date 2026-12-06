Set fso = CreateObject("Scripting.FileSystemObject")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
Set ws = CreateObject("WScript.Shell")
ws.CurrentDirectory = folder
If Not fso.FileExists(folder & "\.venv\Scripts\pythonw.exe") Then
    MsgBox "还没安装环境，请先双击 setup.bat。", 48, "Game Subtitle Tutor"
    WScript.Quit
End If
ws.Run """" & folder & "\.venv\Scripts\pythonw.exe"" ""app.py""", 0, False
