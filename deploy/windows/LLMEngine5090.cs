using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.Management;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace LLMEngine5090App
{
    internal sealed class AppConfig
    {
        public int Port = 8765;
        public int IdleUnload = 1800;
        public string Preload = "inkling-2-mini";
        public string Distro = "Ubuntu-24.04";

        public static string StateDir
        {
            get
            {
                string dir = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "LLM-Engine-5090");
                Directory.CreateDirectory(dir);
                return dir;
            }
        }

        public static string ConfigPath { get { return Path.Combine(StateDir, "config.json"); } }

        public static AppConfig Load()
        {
            AppConfig cfg = new AppConfig();
            try
            {
                if (File.Exists(ConfigPath))
                {
                    string txt = File.ReadAllText(ConfigPath, Encoding.UTF8);
                    int p = JsonUtil.GetInt(txt, "port", cfg.Port);
                    int idle = JsonUtil.GetInt(txt, "idle_unload", cfg.IdleUnload);
                    string pre = JsonUtil.GetString(txt, "preload", cfg.Preload);
                    string dist = JsonUtil.GetString(txt, "distro", cfg.Distro);
                    if (p > 0 && p < 65536) cfg.Port = p;
                    if (idle >= 0) cfg.IdleUnload = idle;
                    if (!string.IsNullOrEmpty(pre)) cfg.Preload = pre;
                    if (!string.IsNullOrEmpty(dist)) cfg.Distro = dist;
                }
            }
            catch { }
            return cfg;
        }

        public void Save()
        {
            try
            {
                string json = string.Format(
                    "{{\n  \"port\": {0},\n  \"idle_unload\": {1},\n  \"preload\": \"{2}\",\n  \"distro\": \"{3}\"\n}}\n",
                    Port, IdleUnload, JsonUtil.Escape(Preload), JsonUtil.Escape(Distro));
                File.WriteAllText(ConfigPath, json, Encoding.UTF8);
            }
            catch { }
        }
    }

    internal static class JsonUtil
    {
        public static string Escape(string s)
        {
            if (s == null) return "";
            return s.Replace("\\", "\\\\").Replace("\"", "\\\"");
        }

        public static string GetString(string json, string key, string fallback)
        {
            if (string.IsNullOrEmpty(json)) return fallback;
            Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*\"([^\"]*)\"");
            return m.Success ? m.Groups[1].Value : fallback;
        }

        public static int GetInt(string json, string key, int fallback)
        {
            if (string.IsNullOrEmpty(json)) return fallback;
            Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*(-?\\d+)");
            int val;
            return (m.Success && int.TryParse(m.Groups[1].Value, out val)) ? val : fallback;
        }

        public static bool GetBool(string json, string key, bool fallback)
        {
            if (string.IsNullOrEmpty(json)) return fallback;
            Match m = Regex.Match(json, "\"" + Regex.Escape(key) + "\"\\s*:\\s*(true|false)");
            return m.Success ? (m.Groups[1].Value == "true") : fallback;
        }
    }

    internal sealed class RouterStatus
    {
        public bool Online;
        public string ActiveModel = "";
        public int VramUsedMb;
        public int VramTotalMb = 32579;
        public bool CoResident;
        public int LoadedCount;
        public string RawJson = "";
    }

    internal sealed class RouterController
    {
        private readonly AppConfig _cfg;

        public RouterController(AppConfig cfg)
        {
            _cfg = cfg;
        }

        public string BaseUrl { get { return "http://127.0.0.1:" + _cfg.Port; } }
        public string UiUrl { get { return BaseUrl + "/ui"; } }
        public string ApiUrl { get { return BaseUrl + "/v1"; } }
        public string LogPathWsl { get { return "/var/tmp/llm_router_5090_" + _cfg.Port + ".log"; } }

        private string PidFilePath
        {
            get { return Path.Combine(AppConfig.StateDir, "router-" + _cfg.Port + ".wsl.pid"); }
        }

        private string LegacyPidFilePath
        {
            get
            {
                return Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "llm-engine-5090", "router-" + _cfg.Port + ".wsl.pid");
            }
        }

        public RouterStatus QueryStatus(int timeoutMs)
        {
            RouterStatus st = new RouterStatus();
            try
            {
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(BaseUrl + "/v1/router/status");
                req.Method = "GET";
                req.Timeout = timeoutMs;
                req.ReadWriteTimeout = timeoutMs;
                req.Proxy = null;
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                using (StreamReader sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    string body = sr.ReadToEnd();
                    st.Online = true;
                    st.RawJson = body;
                    st.ActiveModel = JsonUtil.GetString(body, "active_model", "");
                    st.VramUsedMb = JsonUtil.GetInt(body, "vram_used_mb", 0);
                    st.VramTotalMb = JsonUtil.GetInt(body, "vram_total_mb", 32579);
                    st.CoResident = JsonUtil.GetBool(body, "co_resident", false);
                    st.LoadedCount = JsonUtil.GetInt(body, "loaded_count", 0);
                }
            }
            catch
            {
                st.Online = false;
            }
            return st;
        }

        public bool PostApi(string path, string jsonBody, int timeoutMs)
        {
            try
            {
                byte[] data = Encoding.UTF8.GetBytes(jsonBody);
                HttpWebRequest req = (HttpWebRequest)WebRequest.Create(BaseUrl + path);
                req.Method = "POST";
                req.ContentType = "application/json";
                req.ContentLength = data.Length;
                req.Timeout = timeoutMs;
                req.ReadWriteTimeout = timeoutMs;
                req.Proxy = null;
                using (Stream s = req.GetRequestStream())
                {
                    s.Write(data, 0, data.Length);
                }
                using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                {
                    return ((int)resp.StatusCode >= 200 && (int)resp.StatusCode < 300);
                }
            }
            catch
            {
                return false;
            }
        }

        private void KillPidFile(string path)
        {
            try
            {
                if (!File.Exists(path)) return;
                string raw = File.ReadAllText(path).Trim();
                int pid;
                if (int.TryParse(raw, out pid) && pid > 0)
                {
                    try
                    {
                        Process p = Process.GetProcessById(pid);
                        if (!p.HasExited && string.Equals(p.ProcessName, "wsl", StringComparison.OrdinalIgnoreCase))
                        {
                            p.Kill();
                        }
                    }
                    catch { }
                }
                try { File.Delete(path); } catch { }
            }
            catch { }
        }

        public void StopRouter()
        {
            KillPidFile(PidFilePath);
            KillPidFile(LegacyPidFilePath);

            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "wsl.exe";
                psi.Arguments = string.Format(
                    "-d {0} -- bash -lc \"pkill -f 'llm-engine-5090.*router.*--port {1}' 2>/dev/null || true\"",
                    _cfg.Distro, _cfg.Port);
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                using (Process p = Process.Start(psi))
                {
                    if (p != null) p.WaitForExit(8000);
                }
            }
            catch { }
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct STARTUPINFO
        {
            public int cb;
            public string lpReserved;
            public string lpDesktop;
            public string lpTitle;
            public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
            public short wShowWindow, cbReserved2;
            public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PROCESS_INFORMATION
        {
            public IntPtr hProcess, hThread;
            public int dwProcessId, dwThreadId;
        }

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool CreateProcess(
            string lpApplicationName,
            string lpCommandLine,
            IntPtr lpProcessAttributes,
            IntPtr lpThreadAttributes,
            bool bInheritHandles,
            uint dwCreationFlags,
            IntPtr lpEnvironment,
            string lpCurrentDirectory,
            ref STARTUPINFO lpStartupInfo,
            out PROCESS_INFORMATION lpProcessInformation);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        private static int SpawnDetached(string cmdLine)
        {
            // Primary: WMI Win32_Process.Create spawns completely outside any caller Job Object
            // with zero inherited pipes and SW_HIDE (matches start-router-windows.ps1 behavior).
            try
            {
                using (ManagementClass startupClass = new ManagementClass("Win32_ProcessStartup"))
                using (ManagementObject startup = startupClass.CreateInstance())
                using (ManagementClass procClass = new ManagementClass("Win32_Process"))
                using (ManagementBaseObject inParams = procClass.GetMethodParameters("Create"))
                {
                    startup["ShowWindow"] = (ushort)0; // SW_HIDE
                    inParams["CommandLine"] = cmdLine;
                    inParams["ProcessStartupInformation"] = startup;
                    using (ManagementBaseObject outParams = procClass.InvokeMethod("Create", inParams, null))
                    {
                        uint ret = Convert.ToUInt32(outParams["ReturnValue"]);
                        if (ret == 0)
                        {
                            return Convert.ToInt32(outParams["ProcessId"]);
                        }
                    }
                }
            }
            catch { }

            // Fallback: direct CreateProcess with breakaway/detached flags
            const uint CREATE_NEW_PROCESS_GROUP = 0x00000200;
            const uint DETACHED_PROCESS = 0x00000008;
            const uint CREATE_NO_WINDOW = 0x08000000;
            const uint CREATE_BREAKAWAY_FROM_JOB = 0x01000000;
            const int STARTF_USESHOWWINDOW = 0x00000001;

            STARTUPINFO si = new STARTUPINFO();
            si.cb = Marshal.SizeOf(typeof(STARTUPINFO));
            si.dwFlags = STARTF_USESHOWWINDOW;
            si.wShowWindow = 0;

            PROCESS_INFORMATION pi;
            bool ok = CreateProcess(
                null, cmdLine, IntPtr.Zero, IntPtr.Zero, false,
                CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB,
                IntPtr.Zero, null, ref si, out pi);
            if (!ok)
            {
                ok = CreateProcess(
                    null, cmdLine, IntPtr.Zero, IntPtr.Zero, false,
                    CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW,
                    IntPtr.Zero, null, ref si, out pi);
            }
            if (!ok) return -1;
            int pid = pi.dwProcessId;
            if (pi.hThread != IntPtr.Zero) CloseHandle(pi.hThread);
            if (pi.hProcess != IntPtr.Zero) CloseHandle(pi.hProcess);
            return pid;
        }

        public bool StartRouter(string preloadOverride, bool waitUntilReady, int waitTimeoutSec)
        {
            StopRouter();

            string preload = string.IsNullOrEmpty(preloadOverride) ? _cfg.Preload : preloadOverride;
            if (string.IsNullOrEmpty(preload)) preload = "none";

            string cmdLine = string.Format(
                "wsl.exe -d {0} -- /opt/llm-engine-5090/deploy/run-llm-router-5090.sh {1} {2} {3} {4}",
                _cfg.Distro, _cfg.Port, _cfg.IdleUnload, preload, LogPathWsl);

            int pid = SpawnDetached(cmdLine);
            if (pid <= 0) return false;

            try { File.WriteAllText(PidFilePath, pid.ToString()); } catch { }

            if (!waitUntilReady) return true;

            DateTime deadline = DateTime.UtcNow.AddSeconds(waitTimeoutSec);
            while (DateTime.UtcNow < deadline)
            {
                Thread.Sleep(1000);
                try
                {
                    Process p = Process.GetProcessById(pid);
                    if (p.HasExited) return false;
                }
                catch
                {
                    return false;
                }
                RouterStatus st = QueryStatus(1500);
                if (st.Online)
                {
                    if (preload == "none" || string.Equals(st.ActiveModel, preload, StringComparison.OrdinalIgnoreCase))
                    {
                        return true;
                    }
                }
            }
            return QueryStatus(1500).Online;
        }

        public string ReadRecentLogs(int lines)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "wsl.exe";
                psi.Arguments = string.Format("-d {0} -- tail -n {1} {2}", _cfg.Distro, lines, LogPathWsl);
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardOutput = true;
                psi.RedirectStandardError = true;
                psi.StandardOutputEncoding = Encoding.UTF8;
                using (Process p = Process.Start(psi))
                {
                    if (p == null) return "(log unavailable)";
                    string txt = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(3000);
                    return string.IsNullOrWhiteSpace(txt) ? "(log is empty)" : txt;
                }
            }
            catch (Exception ex)
            {
                return "Failed to read WSL log: " + ex.Message;
            }
        }
    }

    internal static class StartupManager
    {
        private const string RunKeyPath = @"Software\Microsoft\Windows\CurrentVersion\Run";
        private const string ValueName = "LLMEngine5090";

        public static bool IsAutoStartEnabled()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(RunKeyPath, false))
                {
                    if (key == null) return false;
                    object val = key.GetValue(ValueName);
                    return val != null && !string.IsNullOrEmpty(val.ToString());
                }
            }
            catch { return false; }
        }

        public static void SetAutoStart(bool enable)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(RunKeyPath, true))
                {
                    if (key == null) return;
                    if (enable)
                    {
                        string exe = Application.ExecutablePath;
                        key.SetValue(ValueName, "\"" + exe + "\" --minimized");
                    }
                    else
                    {
                        if (key.GetValue(ValueName) != null)
                        {
                            key.DeleteValue(ValueName, false);
                        }
                    }
                }
            }
            catch { }
        }
    }

    internal static class UiTheme
    {
        public static readonly Color BgWindow   = Color.FromArgb(14, 17, 23);
        public static readonly Color BgCard     = Color.FromArgb(22, 27, 36);
        public static readonly Color BgSubtle   = Color.FromArgb(30, 37, 50);
        public static readonly Color BorderCard = Color.FromArgb(42, 50, 66);
        public static readonly Color BorderAct  = Color.FromArgb(56, 189, 248);

        public static readonly Color TextPrimary   = Color.FromArgb(241, 245, 249);
        public static readonly Color TextSecondary = Color.FromArgb(148, 163, 184);
        public static readonly Color TextMuted     = Color.FromArgb(100, 116, 139);

        public static readonly Color AccentBlue   = Color.FromArgb(37, 99, 235);
        public static readonly Color AccentGreen  = Color.FromArgb(22, 163, 74);
        public static readonly Color AccentCyan   = Color.FromArgb(56, 189, 248);
        public static readonly Color AccentAmber  = Color.FromArgb(245, 158, 11);
        public static readonly Color DangerFill   = Color.FromArgb(153, 27, 27);
        public static readonly Color DangerSoft   = Color.FromArgb(58, 30, 36);
        public static readonly Color DangerBorder = Color.FromArgb(127, 46, 56);
        public static readonly Color DangerText   = Color.FromArgb(252, 165, 165);

        public static readonly string UiFont   = PickFont(new string[] { "Pretendard", "Malgun Gothic", "Segoe UI" }, "Malgun Gothic");
        public static readonly string MonoFont = PickFont(new string[] { "Cascadia Mono", "Consolas", "Courier New" }, "Consolas");

        private static string PickFont(string[] candidates, string fallback)
        {
            try
            {
                using (InstalledFontCollection ifc = new InstalledFontCollection())
                {
                    foreach (string name in candidates)
                    {
                        foreach (FontFamily ff in ifc.Families)
                        {
                            if (string.Equals(ff.Name, name, StringComparison.OrdinalIgnoreCase))
                                return ff.Name;
                        }
                    }
                }
            }
            catch { }
            return fallback;
        }

        public static GraphicsPath RoundedRect(Rectangle r, int radius)
        {
            GraphicsPath gp = new GraphicsPath();
            int d = Math.Max(2, radius * 2);
            if (d > r.Width) d = r.Width;
            if (d > r.Height) d = r.Height;
            gp.AddArc(r.X, r.Y, d, d, 180, 90);
            gp.AddArc(r.Right - d, r.Y, d, d, 270, 90);
            gp.AddArc(r.Right - d, r.Bottom - d, d, d, 0, 90);
            gp.AddArc(r.X, r.Bottom - d, d, d, 90, 90);
            gp.CloseFigure();
            return gp;
        }

        public static Color Blend(Color a, Color b, double t)
        {
            int r = (int)Math.Round(a.R + (b.R - a.R) * t);
            int g = (int)Math.Round(a.G + (b.G - a.G) * t);
            int bl = (int)Math.Round(a.B + (b.B - a.B) * t);
            return Color.FromArgb(Math.Max(0, Math.Min(255, r)), Math.Max(0, Math.Min(255, g)), Math.Max(0, Math.Min(255, bl)));
        }

        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

        public static void ApplyDarkTitleBar(IntPtr hwnd)
        {
            if (hwnd == IntPtr.Zero) return;
            try
            {
                int dark = 1;
                if (DwmSetWindowAttribute(hwnd, 20, ref dark, sizeof(int)) != 0)
                {
                    DwmSetWindowAttribute(hwnd, 19, ref dark, sizeof(int));
                }
            }
            catch { }
        }
    }

    internal sealed class RoundedCard : Panel
    {
        public int Radius = 10;
        public Color FillColor = UiTheme.BgCard;
        public Color BorderColor = UiTheme.BorderCard;

        public RoundedCard()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            BackColor = UiTheme.BgWindow;
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            using (SolidBrush bg = new SolidBrush(Parent != null ? Parent.BackColor : UiTheme.BgWindow))
            {
                e.Graphics.FillRectangle(bg, ClientRectangle);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            Rectangle rect = new Rectangle(0, 0, Width - 1, Height - 1);
            using (GraphicsPath gp = UiTheme.RoundedRect(rect, Radius))
            using (SolidBrush br = new SolidBrush(FillColor))
            using (Pen pen = new Pen(BorderColor, 1f))
            {
                e.Graphics.FillPath(br, gp);
                e.Graphics.DrawPath(pen, gp);
            }
        }
    }

    internal sealed class ModernButton : Control
    {
        public int Radius = 8;
        public Color FillColor = UiTheme.BgSubtle;
        public Color BorderColor = UiTheme.BorderCard;
        public Color ActiveBorderColor = UiTheme.BorderAct;
        public bool IsActive = false;

        private bool _hover;
        private bool _down;

        public ModernButton()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw | ControlStyles.StandardClick | ControlStyles.StandardDoubleClick, true);
            Cursor = Cursors.Hand;
            ForeColor = UiTheme.TextPrimary;
            TabStop = false;
        }

        public void SetActive(bool active)
        {
            if (IsActive != active)
            {
                IsActive = active;
                Invalidate();
            }
        }

        protected override void OnMouseEnter(EventArgs e) { _hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { _hover = false; _down = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnMouseDown(MouseEventArgs e) { if (e.Button == MouseButtons.Left) { _down = true; Invalidate(); } base.OnMouseDown(e); }
        protected override void OnMouseUp(MouseEventArgs e) { _down = false; Invalidate(); base.OnMouseUp(e); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnTextChanged(EventArgs e) { Invalidate(); base.OnTextChanged(e); }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            using (SolidBrush bg = new SolidBrush(Parent != null ? Parent.BackColor : UiTheme.BgWindow))
            {
                e.Graphics.FillRectangle(bg, ClientRectangle);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            Rectangle rect = new Rectangle(0, 0, Width - 1, Height - 1);

            Color fill = FillColor;
            Color border = IsActive ? ActiveBorderColor : BorderColor;
            Color fg = ForeColor;

            if (!Enabled)
            {
                fill = UiTheme.Blend(FillColor, UiTheme.BgWindow, 0.45);
                fg = UiTheme.TextMuted;
                border = UiTheme.Blend(BorderColor, UiTheme.BgWindow, 0.45);
            }
            else if (IsActive)
            {
                fill = UiTheme.Blend(FillColor, UiTheme.AccentCyan, _hover ? 0.22 : 0.14);
                fg = Color.White;
            }
            else if (_down)
            {
                fill = UiTheme.Blend(FillColor, Color.Black, 0.18);
            }
            else if (_hover)
            {
                fill = UiTheme.Blend(FillColor, Color.White, 0.09);
                border = UiTheme.Blend(BorderColor, Color.White, 0.16);
            }

            using (GraphicsPath gp = UiTheme.RoundedRect(rect, Radius))
            using (SolidBrush br = new SolidBrush(fill))
            using (Pen pen = new Pen(border, IsActive ? 1.5f : 1f))
            {
                e.Graphics.FillPath(br, gp);
                e.Graphics.DrawPath(pen, gp);
            }

            TextRenderer.DrawText(
                e.Graphics,
                Text,
                Font,
                ClientRectangle,
                fg,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
        }
    }

    internal sealed class StatusPill : Control
    {
        public Color PillFill = Color.FromArgb(20, 83, 45);
        public Color PillBorder = Color.FromArgb(34, 197, 94);
        public Color DotColor = Color.FromArgb(74, 222, 128);
        public int Radius = 12;

        public StatusPill()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            ForeColor = Color.FromArgb(220, 252, 231);
        }

        public void SetState(string text, Color fill, Color border, Color dot, Color fg)
        {
            Text = text;
            PillFill = fill;
            PillBorder = border;
            DotColor = dot;
            ForeColor = fg;
            Invalidate();
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            using (SolidBrush bg = new SolidBrush(Parent != null ? Parent.BackColor : UiTheme.BgCard))
            {
                e.Graphics.FillRectangle(bg, ClientRectangle);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            Rectangle rect = new Rectangle(0, 0, Width - 1, Height - 1);
            using (GraphicsPath gp = UiTheme.RoundedRect(rect, Height / 2))
            using (SolidBrush br = new SolidBrush(PillFill))
            using (Pen pen = new Pen(PillBorder, 1f))
            {
                e.Graphics.FillPath(br, gp);
                e.Graphics.DrawPath(pen, gp);
            }

            int dotD = Math.Max(6, Height / 4);
            int dotX = Math.Max(10, Height / 3);
            int dotY = (Height - dotD) / 2;
            using (SolidBrush db = new SolidBrush(DotColor))
            {
                e.Graphics.FillEllipse(db, dotX, dotY, dotD, dotD);
            }

            Rectangle textRect = new Rectangle(dotX + dotD + 4, 0, Width - (dotX + dotD + 10), Height);
            TextRenderer.DrawText(
                e.Graphics,
                Text,
                Font,
                textRect,
                ForeColor,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.SingleLine | TextFormatFlags.NoPrefix);
        }
    }

    internal sealed class RoundedVramBar : Control
    {
        public double Ratio = 0.0;
        public Color TrackColor = Color.FromArgb(35, 42, 56);
        public Color BarColor = UiTheme.AccentCyan;

        public RoundedVramBar()
        {
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.UserPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
        }

        public void SetProgress(double ratio, Color color)
        {
            Ratio = Math.Max(0.0, Math.Min(1.0, ratio));
            BarColor = color;
            Invalidate();
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            using (SolidBrush bg = new SolidBrush(Parent != null ? Parent.BackColor : UiTheme.BgCard))
            {
                e.Graphics.FillRectangle(bg, ClientRectangle);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            int r = Math.Max(3, Height / 2);
            Rectangle track = new Rectangle(0, 0, Width - 1, Height - 1);
            using (GraphicsPath gp = UiTheme.RoundedRect(track, r))
            using (SolidBrush tb = new SolidBrush(TrackColor))
            {
                e.Graphics.FillPath(tb, gp);
                int fw = (int)Math.Round(Width * Ratio);
                if (fw > 2)
                {
                    e.Graphics.SetClip(gp);
                    Rectangle fillRect = new Rectangle(0, 0, fw, Height);
                    using (GraphicsPath fp = UiTheme.RoundedRect(fillRect, r))
                    using (SolidBrush fb = new SolidBrush(BarColor))
                    {
                        e.Graphics.FillPath(fb, fp);
                    }
                    e.Graphics.ResetClip();
                }
            }
        }
    }

    internal sealed class ControlForm : Form
    {
        private readonly AppConfig _cfg;
        private readonly RouterController _ctrl;
        private readonly Icon _appIcon;
        private readonly NotifyIcon _tray;
        private readonly System.Windows.Forms.Timer _pollTimer;
        private readonly ToolStripMenuItem _miStatus;
        private readonly ToolStripMenuItem _miToggle;
        private readonly float _scale;

        private readonly StatusPill _pillBadge;
        private readonly Label _lblModel;
        private readonly Label _lblVram;
        private readonly RoundedVramBar _vramBar;
        private readonly Label _lblActionMsg;

        private readonly ModernButton _btnStart;
        private readonly ModernButton _btnStop;
        private readonly ModernButton _btnOpenUi;
        private readonly ModernButton _btnCopyApi;

        private readonly ModernButton _btnInk;
        private readonly ModernButton _btnQ38;
        private readonly ModernButton _btnRaonNv4;
        private readonly ModernButton _btnRaonFp8;
        private readonly ModernButton _btnUnload;

        private readonly ComboBox _cmbPreload;
        private readonly CheckBox _chkAutoStart;

        private bool _isOnline;
        private bool _busy;
        private bool _allowExit;
        private volatile bool _pollInFlight;

        private int S(int px) { return (int)Math.Round(px * _scale); }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            UiTheme.ApplyDarkTitleBar(Handle);
        }

        public ControlForm(AppConfig cfg, RouterController ctrl, bool startMinimized)
        {
            _cfg = cfg;
            _ctrl = ctrl;

            using (Graphics g = CreateGraphics())
            {
                _scale = Math.Max(1.0f, g.DpiX / 96.0f);
            }

            _appIcon = LoadAppIcon();
            Text = "LLM Engine 5090";
            Icon = _appIcon;
            AutoScaleMode = AutoScaleMode.None;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(S(480), S(496));
            BackColor = UiTheme.BgWindow;
            ForeColor = UiTheme.TextPrimary;
            Font = new Font(UiTheme.UiFont, 9.5f, FontStyle.Regular);
            DoubleBuffered = true;

            int pad = S(16);
            int cardW = S(448);

            // 1. Header Card
            RoundedCard header = new RoundedCard();
            header.Radius = S(10);
            header.SetBounds(pad, S(14), cardW, S(68));
            Controls.Add(header);

            Label lblTitle = new Label();
            lblTitle.Text = "LLM Engine 5090";
            lblTitle.BackColor = UiTheme.BgCard;
            lblTitle.Font = new Font(UiTheme.UiFont, 12.5f, FontStyle.Bold);
            lblTitle.ForeColor = UiTheme.TextPrimary;
            lblTitle.SetBounds(S(16), S(11), S(270), S(26));
            header.Controls.Add(lblTitle);

            Label lblSub = new Label();
            lblSub.Text = "RTX 5090 Blackwell Local Router  ·  :" + _cfg.Port;
            lblSub.BackColor = UiTheme.BgCard;
            lblSub.Font = new Font(UiTheme.UiFont, 8.5f, FontStyle.Regular);
            lblSub.ForeColor = UiTheme.TextSecondary;
            lblSub.SetBounds(S(16), S(39), S(300), S(20));
            header.Controls.Add(lblSub);

            _pillBadge = new StatusPill();
            _pillBadge.Font = new Font(UiTheme.MonoFont, 8.5f, FontStyle.Bold);
            _pillBadge.SetBounds(S(332), S(20), S(100), S(28));
            _pillBadge.SetState("CHECKING", UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextSecondary, UiTheme.TextPrimary);
            header.Controls.Add(_pillBadge);

            // 2. Status / VRAM Card
            RoundedCard statusCard = new RoundedCard();
            statusCard.Radius = S(10);
            statusCard.SetBounds(pad, S(92), cardW, S(74));
            Controls.Add(statusCard);

            _lblModel = new Label();
            _lblModel.Text = "활성 모델: 확인 중...";
            _lblModel.BackColor = UiTheme.BgCard;
            _lblModel.Font = new Font(UiTheme.UiFont, 9.5f, FontStyle.Bold);
            _lblModel.ForeColor = UiTheme.TextPrimary;
            _lblModel.SetBounds(S(16), S(13), S(254), S(22));
            statusCard.Controls.Add(_lblModel);

            _lblVram = new Label();
            _lblVram.Text = "VRAM -- / 32.0 GiB";
            _lblVram.BackColor = UiTheme.BgCard;
            _lblVram.Font = new Font(UiTheme.MonoFont, 8.8f, FontStyle.Regular);
            _lblVram.ForeColor = UiTheme.TextSecondary;
            _lblVram.TextAlign = ContentAlignment.MiddleRight;
            _lblVram.SetBounds(S(272), S(13), S(160), S(22));
            statusCard.Controls.Add(_lblVram);

            _vramBar = new RoundedVramBar();
            _vramBar.SetBounds(S(16), S(45), S(416), S(12));
            statusCard.Controls.Add(_vramBar);

            // 3. Primary Actions Row
            int btnGap = S(10);
            int btnW3 = (cardW - btnGap * 2) / 3;
            _btnStart = MakeButton("엔진 시작", pad, S(178), btnW3, S(38), UiTheme.AccentGreen, Color.FromArgb(34, 197, 94), Color.White);
            _btnStart.Click += delegate { TriggerStartRouter(); };
            Controls.Add(_btnStart);

            _btnStop = MakeButton("엔진 중지", pad + btnW3 + btnGap, S(178), btnW3, S(38), UiTheme.DangerFill, UiTheme.DangerBorder, Color.White);
            _btnStop.Click += delegate { TriggerStopRouter(); };
            Controls.Add(_btnStop);

            _btnOpenUi = MakeButton("웹 UI 열기", pad + (btnW3 + btnGap) * 2, S(178), cardW - (btnW3 + btnGap) * 2, S(38), UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnOpenUi.Click += delegate { OpenBrowser(_ctrl.UiUrl); };
            Controls.Add(_btnOpenUi);

            // 4. Quick Model Switch Card (2x2 models + Unload)
            RoundedCard quickCard = new RoundedCard();
            quickCard.Radius = S(10);
            quickCard.SetBounds(pad, S(228), cardW, S(140));
            Controls.Add(quickCard);

            Label lblQuick = new Label();
            lblQuick.Text = "빠른 모델 전환 / VRAM 제어";
            lblQuick.BackColor = UiTheme.BgCard;
            lblQuick.Font = new Font(UiTheme.UiFont, 8.5f, FontStyle.Bold);
            lblQuick.ForeColor = UiTheme.TextSecondary;
            lblQuick.SetBounds(S(16), S(11), S(240), S(18));
            quickCard.Controls.Add(lblQuick);

            _btnUnload = MakeButton("VRAM 해제", S(338), S(8), S(94), S(24), UiTheme.DangerSoft, UiTheme.DangerBorder, UiTheme.DangerText);
            _btnUnload.Font = new Font(UiTheme.UiFont, 8.2f, FontStyle.Bold);
            _btnUnload.Radius = S(6);
            _btnUnload.Click += delegate { TriggerApiAction("/v1/router/unload", "{}", "VRAM 언로드 중..."); };
            quickCard.Controls.Add(_btnUnload);

            int mPad = S(16);
            int mGap = S(8);
            int mW = (cardW - mPad * 2 - mGap) / 2;
            int mH = S(38);

            _btnInk = MakeButton("Inkling-2-Mini · NV4", mPad, S(40), mW, mH, UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnInk.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"inkling-2-mini\"}", "Inkling-2-Mini 로딩 중..."); };
            quickCard.Controls.Add(_btnInk);

            _btnQ38 = MakeButton("Qwen3.8-27B · NV4", mPad + mW + mGap, S(40), mW, mH, UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnQ38.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"qwen3.8-27b\"}", "Qwen3.8-27B 로딩 중..."); };
            quickCard.Controls.Add(_btnQ38);

            _btnRaonNv4 = MakeButton("Raon-1-Mini · NV4", mPad, S(40) + mH + mGap, mW, mH, UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnRaonNv4.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini-nvfp4\"}", "Raon-1-Mini NVFP4 로딩 중..."); };
            quickCard.Controls.Add(_btnRaonNv4);

            _btnRaonFp8 = MakeButton("Raon-1-Mini · FP8", mPad + mW + mGap, S(40) + mH + mGap, mW, mH, UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnRaonFp8.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini\"}", "Raon-1-Mini FP8 로딩 중..."); };
            quickCard.Controls.Add(_btnRaonFp8);

            // 5. Settings Card
            RoundedCard cfgPanel = new RoundedCard();
            cfgPanel.Radius = S(10);
            cfgPanel.SetBounds(pad, S(380), cardW, S(74));
            Controls.Add(cfgPanel);

            Label lblPre = new Label();
            lblPre.Text = "기본 시작 모델";
            lblPre.BackColor = UiTheme.BgCard;
            lblPre.Font = new Font(UiTheme.UiFont, 8.8f, FontStyle.Regular);
            lblPre.ForeColor = UiTheme.TextSecondary;
            lblPre.SetBounds(S(16), S(14), S(94), S(22));
            cfgPanel.Controls.Add(lblPre);

            _cmbPreload = new ComboBox();
            _cmbPreload.DropDownStyle = ComboBoxStyle.DropDownList;
            _cmbPreload.Font = new Font(UiTheme.MonoFont, 8.8f, FontStyle.Regular);
            _cmbPreload.Items.AddRange(new object[] { "inkling-2-mini", "qwen3.8-27b", "raon-1-mini-nvfp4", "raon-1-mini", "none" });
            _cmbPreload.SelectedItem = _cmbPreload.Items.Contains(_cfg.Preload) ? _cfg.Preload : "inkling-2-mini";
            _cmbPreload.BackColor = UiTheme.BgSubtle;
            _cmbPreload.ForeColor = UiTheme.TextPrimary;
            _cmbPreload.FlatStyle = FlatStyle.Flat;
            _cmbPreload.SetBounds(S(114), S(11), S(162), S(26));
            _cmbPreload.SelectedIndexChanged += delegate
            {
                if (_cmbPreload.SelectedItem != null)
                {
                    _cfg.Preload = _cmbPreload.SelectedItem.ToString();
                    _cfg.Save();
                }
            };
            cfgPanel.Controls.Add(_cmbPreload);

            _btnCopyApi = MakeButton("API 복사", S(284), S(10), S(74), S(26), UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            _btnCopyApi.Font = new Font(UiTheme.UiFont, 8.3f, FontStyle.Regular);
            _btnCopyApi.Radius = S(6);
            _btnCopyApi.Click += delegate
            {
                try
                {
                    Clipboard.SetText(_ctrl.ApiUrl);
                    SetActionMessage("클립보드 복사됨: " + _ctrl.ApiUrl);
                }
                catch { }
            };
            cfgPanel.Controls.Add(_btnCopyApi);

            ModernButton btnLogs = MakeButton("로그", S(364), S(10), S(68), S(26), UiTheme.BgSubtle, UiTheme.BorderCard, UiTheme.TextPrimary);
            btnLogs.Font = new Font(UiTheme.UiFont, 8.3f, FontStyle.Regular);
            btnLogs.Radius = S(6);
            btnLogs.Click += delegate { ShowLogsDialog(); };
            cfgPanel.Controls.Add(btnLogs);

            _chkAutoStart = new CheckBox();
            _chkAutoStart.Text = "Windows 로그인 시 트레이로 자동 실행";
            _chkAutoStart.BackColor = UiTheme.BgCard;
            _chkAutoStart.Font = new Font(UiTheme.UiFont, 8.8f, FontStyle.Regular);
            _chkAutoStart.ForeColor = UiTheme.TextSecondary;
            _chkAutoStart.AutoSize = true;
            _chkAutoStart.Location = new Point(S(16), S(45));
            _chkAutoStart.Checked = StartupManager.IsAutoStartEnabled();
            _chkAutoStart.CheckedChanged += delegate
            {
                StartupManager.SetAutoStart(_chkAutoStart.Checked);
                SetActionMessage(_chkAutoStart.Checked ? "Windows 자동 실행 활성화됨" : "Windows 자동 실행 해제됨");
            };
            cfgPanel.Controls.Add(_chkAutoStart);

            // 6. Footer status + Exit button
            _lblActionMsg = new Label();
            _lblActionMsg.Text = "창을 닫으면 트레이에서 계속 실행됩니다.";
            _lblActionMsg.BackColor = UiTheme.BgWindow;
            _lblActionMsg.Font = new Font(UiTheme.UiFont, 8.3f, FontStyle.Regular);
            _lblActionMsg.ForeColor = UiTheme.TextMuted;
            _lblActionMsg.SetBounds(S(18), S(464), S(322), S(20));
            Controls.Add(_lblActionMsg);

            ModernButton btnQuitAll = MakeButton("엔진 끄고 종료", S(346), S(460), S(118), S(26), UiTheme.DangerSoft, UiTheme.DangerBorder, UiTheme.DangerText);
            btnQuitAll.Font = new Font(UiTheme.UiFont, 8.3f, FontStyle.Bold);
            btnQuitAll.Radius = S(6);
            btnQuitAll.Click += delegate { StopAndExit(); };
            Controls.Add(btnQuitAll);

            // Tray Icon & Context Menu
            _tray = new NotifyIcon();
            _tray.Icon = _appIcon;
            _tray.Text = "LLM Engine 5090 (:" + _cfg.Port + ")";
            _tray.Visible = true;
            _tray.DoubleClick += delegate { ShowAndActivate(); };

            ContextMenuStrip menu = new ContextMenuStrip();
            _miStatus = new ToolStripMenuItem("상태 확인 중...");
            _miStatus.Enabled = false;

            ToolStripMenuItem miShow = new ToolStripMenuItem("제어 창 열기");
            miShow.Font = new Font(miShow.Font, FontStyle.Bold);
            miShow.Click += delegate { ShowAndActivate(); };

            ToolStripMenuItem miUi = new ToolStripMenuItem("웹 Control Center 열기 (:" + _cfg.Port + ")");
            miUi.Click += delegate { OpenBrowser(_ctrl.UiUrl); };

            _miToggle = new ToolStripMenuItem("엔진 시작");
            _miToggle.Click += delegate
            {
                if (_isOnline) TriggerStopRouter();
                else TriggerStartRouter();
            };

            ToolStripMenuItem miInk = new ToolStripMenuItem("모델 전환: Inkling-2-Mini (NV4)");
            miInk.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"inkling-2-mini\"}", "Inkling-2-Mini 로딩 중..."); };

            ToolStripMenuItem miQ38 = new ToolStripMenuItem("모델 전환: Qwen3.8-27B (NV4)");
            miQ38.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"qwen3.8-27b\"}", "Qwen3.8-27B 로딩 중..."); };

            ToolStripMenuItem miRaonNv4 = new ToolStripMenuItem("모델 전환: Raon-1-Mini (NV4)");
            miRaonNv4.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini-nvfp4\"}", "Raon-1-Mini NVFP4 로딩 중..."); };

            ToolStripMenuItem miRaonFp8 = new ToolStripMenuItem("모델 전환: Raon-1-Mini (FP8)");
            miRaonFp8.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini\"}", "Raon-1-Mini FP8 로딩 중..."); };

            ToolStripMenuItem miUnload = new ToolStripMenuItem("VRAM 해제 (0 GB 대기)");
            miUnload.Click += delegate { TriggerApiAction("/v1/router/unload", "{}", "VRAM 언로드 중..."); };

            ToolStripMenuItem miExitKeep = new ToolStripMenuItem("트레이만 닫기 (엔진 유지)");
            miExitKeep.Click += delegate
            {
                _allowExit = true;
                Close();
            };

            ToolStripMenuItem miExitStop = new ToolStripMenuItem("엔진 중지 후 완전 종료");
            miExitStop.Click += delegate { StopAndExit(); };

            menu.Items.Add(_miStatus);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(miShow);
            menu.Items.Add(miUi);
            menu.Items.Add(_miToggle);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(miInk);
            menu.Items.Add(miQ38);
            menu.Items.Add(miRaonNv4);
            menu.Items.Add(miRaonFp8);
            menu.Items.Add(miUnload);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(miExitKeep);
            menu.Items.Add(miExitStop);
            _tray.ContextMenuStrip = menu;

            _pollTimer = new System.Windows.Forms.Timer();
            _pollTimer.Interval = 2500;
            _pollTimer.Tick += delegate { PollStatusAsync(); };
            _pollTimer.Start();

            FormClosing += delegate(object s, FormClosingEventArgs e)
            {
                if (!_allowExit && e.CloseReason == CloseReason.UserClosing)
                {
                    e.Cancel = true;
                    Hide();
                    ShowInTaskbar = false;
                }
            };

            if (startMinimized)
            {
                WindowState = FormWindowState.Minimized;
                ShowInTaskbar = false;
                Shown += delegate { Hide(); };
            }

            // Initial check & auto-start if offline
            ThreadPool.QueueUserWorkItem(delegate
            {
                RouterStatus st = _ctrl.QueryStatus(1500);
                if (!st.Online)
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        SetActionMessage("라우터가 오프라인입니다. 자동 시작 중...");
                        TriggerStartRouter();
                    });
                }
                else
                {
                    BeginInvoke((MethodInvoker)delegate { ApplyStatus(st); });
                }
            });
        }

        private ModernButton MakeButton(string text, int x, int y, int w, int h, Color bg, Color border, Color fg)
        {
            ModernButton b = new ModernButton();
            b.Text = text;
            b.SetBounds(x, y, w, h);
            b.FillColor = bg;
            b.BorderColor = border;
            b.ForeColor = fg;
            b.Radius = S(8);
            b.Font = new Font(UiTheme.UiFont, 9f, FontStyle.Bold);
            return b;
        }

        private static Icon LoadAppIcon()
        {
            try
            {
                string localIco = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "llm-engine-5090.ico");
                if (File.Exists(localIco)) return new Icon(localIco);
                Icon assoc = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
                if (assoc != null) return assoc;
            }
            catch { }
            return SystemIcons.Application;
        }

        public void ShowAndActivate()
        {
            if (InvokeRequired)
            {
                BeginInvoke((MethodInvoker)ShowAndActivate);
                return;
            }
            ShowInTaskbar = true;
            Show();
            if (WindowState == FormWindowState.Minimized)
            {
                WindowState = FormWindowState.Normal;
            }
            Activate();
            BringToFront();
        }

        private void SetActionMessage(string msg)
        {
            if (InvokeRequired)
            {
                BeginInvoke((MethodInvoker)delegate { SetActionMessage(msg); });
                return;
            }
            _lblActionMsg.Text = msg;
        }

        private void SetBusy(bool busy, string statusBadge)
        {
            if (InvokeRequired)
            {
                BeginInvoke((MethodInvoker)delegate { SetBusy(busy, statusBadge); });
                return;
            }
            _busy = busy;
            _btnStart.Enabled = !busy;
            _btnStop.Enabled = !busy;
            _btnInk.Enabled = !busy;
            _btnQ38.Enabled = !busy;
            _btnRaonNv4.Enabled = !busy;
            _btnRaonFp8.Enabled = !busy;
            _btnUnload.Enabled = !busy;
            if (!string.IsNullOrEmpty(statusBadge))
            {
                _pillBadge.SetState(
                    statusBadge,
                    Color.FromArgb(69, 46, 12),
                    Color.FromArgb(217, 119, 6),
                    Color.FromArgb(251, 191, 36),
                    Color.FromArgb(254, 243, 199));
            }
        }

        private void TriggerStartRouter()
        {
            if (_busy) return;
            string pre = _cfg.Preload;
            SetBusy(true, "STARTING");
            SetActionMessage("RTX 5090 라우터 시작 중 (" + pre + ")...");
            _tray.ShowBalloonTip(2500, "LLM Engine 5090", "라우터 시작 중 (" + pre + ")...", ToolTipIcon.Info);

            ThreadPool.QueueUserWorkItem(delegate
            {
                bool ok = _ctrl.StartRouter(pre, true, 90);
                RouterStatus st = _ctrl.QueryStatus(2000);
                BeginInvoke((MethodInvoker)delegate
                {
                    SetBusy(false, null);
                    ApplyStatus(st);
                    if (ok && st.Online)
                    {
                        SetActionMessage("엔진 준비 완료 · :" + _cfg.Port);
                        _tray.ShowBalloonTip(2500, "LLM Engine 5090", "엔진 준비 완료 (" + st.ActiveModel + ")", ToolTipIcon.Info);
                    }
                    else
                    {
                        SetActionMessage("시작 실패 또는 타임아웃 — [로그] 버튼을 확인하세요.");
                    }
                });
            });
        }

        private void TriggerStopRouter()
        {
            if (_busy) return;
            SetBusy(true, "STOPPING");
            SetActionMessage("라우터 및 WSL2 엔진 중지 중...");

            ThreadPool.QueueUserWorkItem(delegate
            {
                _ctrl.StopRouter();
                RouterStatus st = _ctrl.QueryStatus(1000);
                BeginInvoke((MethodInvoker)delegate
                {
                    SetBusy(false, null);
                    ApplyStatus(st);
                    SetActionMessage("엔진이 안전하게 중지되었습니다.");
                    _tray.ShowBalloonTip(2000, "LLM Engine 5090", "라우터가 중지되었습니다.", ToolTipIcon.Info);
                });
            });
        }

        private void TriggerApiAction(string path, string body, string msg)
        {
            if (_busy) return;
            if (!_isOnline)
            {
                SetActionMessage("엔진이 꺼져 있습니다. 먼저 [엔진 시작]을 눌러주세요.");
                return;
            }
            SetBusy(true, "LOADING");
            SetActionMessage(msg);
            ThreadPool.QueueUserWorkItem(delegate
            {
                bool ok = _ctrl.PostApi(path, body, 120000);
                RouterStatus st = _ctrl.QueryStatus(2000);
                BeginInvoke((MethodInvoker)delegate
                {
                    SetBusy(false, null);
                    ApplyStatus(st);
                    SetActionMessage(ok ? "요청 완료 · 활성 모델: " + (string.IsNullOrEmpty(st.ActiveModel) ? "대기 (0 GB)" : st.ActiveModel) : "요청 실패 — 로그를 확인하세요.");
                });
            });
        }

        private void StopAndExit()
        {
            SetBusy(true, "STOPPING");
            SetActionMessage("엔진 종료 중...");
            ThreadPool.QueueUserWorkItem(delegate
            {
                _ctrl.StopRouter();
                BeginInvoke((MethodInvoker)delegate
                {
                    _allowExit = true;
                    Close();
                });
            });
        }

        private void PollStatusAsync()
        {
            if (_pollInFlight || _busy) return;
            _pollInFlight = true;
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    RouterStatus st = _ctrl.QueryStatus(1200);
                    if (!IsDisposed && IsHandleCreated)
                    {
                        BeginInvoke((MethodInvoker)delegate { ApplyStatus(st); });
                    }
                }
                catch { }
                finally
                {
                    _pollInFlight = false;
                }
            });
        }

        private void ApplyStatus(RouterStatus st)
        {
            _isOnline = st.Online;
            if (st.Online)
            {
                double usedG = Math.Round(st.VramUsedMb / 1024.0, 1);
                double totG = Math.Round(Math.Max(st.VramTotalMb, 1) / 1024.0, 1);
                string act = (st.CoResident && st.LoadedCount >= 2)
                    ? "Dual Co-Res"
                    : (!string.IsNullOrEmpty(st.ActiveModel) ? st.ActiveModel : "Standby (0 GB)");

                _pillBadge.SetState(
                    "LIVE",
                    Color.FromArgb(20, 64, 38),
                    Color.FromArgb(34, 197, 94),
                    Color.FromArgb(74, 222, 128),
                    Color.FromArgb(220, 252, 231));
                _lblModel.Text = "활성 모델: " + act;
                _lblVram.Text = string.Format("VRAM {0:0.0} / {1:0.0} GiB", usedG, totG);

                double ratio = Math.Min(1.0, Math.Max(0.0, (double)st.VramUsedMb / Math.Max(st.VramTotalMb, 1)));
                _vramBar.SetProgress(ratio, ratio > 0.88 ? UiTheme.AccentAmber : UiTheme.AccentCyan);

                _btnInk.SetActive(string.Equals(st.ActiveModel, "inkling-2-mini", StringComparison.OrdinalIgnoreCase));
                _btnQ38.SetActive(string.Equals(st.ActiveModel, "qwen3.8-27b", StringComparison.OrdinalIgnoreCase));
                _btnRaonNv4.SetActive(string.Equals(st.ActiveModel, "raon-1-mini-nvfp4", StringComparison.OrdinalIgnoreCase));
                _btnRaonFp8.SetActive(string.Equals(st.ActiveModel, "raon-1-mini", StringComparison.OrdinalIgnoreCase));

                _btnStart.Text = "재시작";
                _btnStart.FillColor = UiTheme.AccentBlue;
                _btnStart.BorderColor = Color.FromArgb(59, 130, 246);
                _btnStart.Invalidate();

                _miToggle.Text = "엔진 중지";
                _miStatus.Text = string.Format("LIVE · {0} · {1:0.0}/{2:0.0} GiB", act, usedG, totG);

                string tip = string.Format("LLM Engine 5090 (:{0}) - {1} ({2:0.0}G)", _cfg.Port, act, usedG);
                if (tip.Length > 63) tip = tip.Substring(0, 63);
                _tray.Text = tip;
            }
            else
            {
                _pillBadge.SetState(
                    "OFFLINE",
                    UiTheme.BgSubtle,
                    UiTheme.BorderCard,
                    UiTheme.TextMuted,
                    UiTheme.TextSecondary);
                _lblModel.Text = "활성 모델: 중지됨";
                _lblVram.Text = "VRAM 0.0 / 32.0 GiB";
                _vramBar.SetProgress(0.0, UiTheme.AccentCyan);

                _btnInk.SetActive(false);
                _btnQ38.SetActive(false);
                _btnRaonNv4.SetActive(false);
                _btnRaonFp8.SetActive(false);

                _btnStart.Text = "엔진 시작";
                _btnStart.FillColor = UiTheme.AccentGreen;
                _btnStart.BorderColor = Color.FromArgb(34, 197, 94);
                _btnStart.Invalidate();

                _miToggle.Text = "엔진 시작";
                _miStatus.Text = "OFFLINE (클릭하여 시작)";
                _tray.Text = "LLM Engine 5090 (:" + _cfg.Port + ") - Offline";
            }
        }

        private void ShowLogsDialog()
        {
            Form f = new Form();
            f.Text = "LLM Engine 5090 Router Log";
            f.Icon = _appIcon;
            f.Size = new Size(S(760), S(460));
            f.StartPosition = FormStartPosition.CenterParent;
            f.BackColor = UiTheme.BgWindow;
            f.ForeColor = UiTheme.TextPrimary;
            f.HandleCreated += delegate { UiTheme.ApplyDarkTitleBar(f.Handle); };

            TextBox tb = new TextBox();
            tb.Multiline = true;
            tb.ReadOnly = true;
            tb.ScrollBars = ScrollBars.Both;
            tb.WordWrap = false;
            tb.BorderStyle = BorderStyle.None;
            tb.Dock = DockStyle.Fill;
            tb.BackColor = Color.FromArgb(12, 14, 18);
            tb.ForeColor = Color.FromArgb(196, 214, 236);
            tb.Font = new Font(UiTheme.MonoFont, 9f);
            tb.Text = _ctrl.ReadRecentLogs(120).Replace("\r\n", "\n").Replace("\n", "\r\n");
            tb.SelectionStart = tb.Text.Length;
            tb.ScrollToCaret();
            f.Controls.Add(tb);

            f.Show(this);
        }

        private static void OpenBrowser(string url)
        {
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
            catch { }
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing)
            {
                if (_pollTimer != null) _pollTimer.Dispose();
                if (_tray != null)
                {
                    _tray.Visible = false;
                    _tray.Dispose();
                }
            }
            base.Dispose(disposing);
        }
    }

    internal static class Program
    {
        [DllImport("user32.dll")]
        private static extern bool SetProcessDpiAwarenessContext(IntPtr dpiContext);

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        private static void EnableHighDpi()
        {
            try
            {
                // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4 (crisp native fonts on Win10/11 high-DPI displays)
                if (SetProcessDpiAwarenessContext(new IntPtr(-4))) return;
            }
            catch { }
            try { SetProcessDPIAware(); } catch { }
        }

        [STAThread]
        private static int Main(string[] args)
        {
            EnableHighDpi();
            AppConfig cfg = AppConfig.Load();
            bool minimized = false;
            bool cmdStart = false;
            bool cmdStop = false;
            bool cmdStatus = false;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i].ToLowerInvariant();
                if (a == "--minimized" || a == "-m") minimized = true;
                else if (a == "--start") cmdStart = true;
                else if (a == "--stop") cmdStop = true;
                else if (a == "--status") cmdStatus = true;
                else if (a == "--port" && i + 1 < args.Length)
                {
                    int p;
                    if (int.TryParse(args[++i], out p) && p > 0) cfg.Port = p;
                }
                else if (a == "--preload" && i + 1 < args.Length)
                {
                    cfg.Preload = args[++i];
                }
            }

            RouterController ctrl = new RouterController(cfg);

            if (cmdStop)
            {
                ctrl.StopRouter();
                return 0;
            }
            if (cmdStart)
            {
                return ctrl.StartRouter(cfg.Preload, true, 90) ? 0 : 1;
            }
            if (cmdStatus)
            {
                RouterStatus st = ctrl.QueryStatus(2000);
                return st.Online ? 0 : 1;
            }

            string mutexName = "Global\\LLMEngine5090_App_" + cfg.Port;
            string wakeEventName = "Global\\LLMEngine5090_Wake_" + cfg.Port;
            bool createdNew = false;

            using (Mutex mutex = new Mutex(true, mutexName, out createdNew))
            {
                if (!createdNew)
                {
                    try
                    {
                        using (EventWaitHandle ev = EventWaitHandle.OpenExisting(wakeEventName))
                        {
                            ev.Set();
                        }
                    }
                    catch { }
                    return 0;
                }

                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);

                using (EventWaitHandle wakeEv = new EventWaitHandle(false, EventResetMode.AutoReset, wakeEventName))
                using (ControlForm form = new ControlForm(cfg, ctrl, minimized))
                {
                    bool stopping = false;
                    Thread wakeThread = new Thread(delegate()
                    {
                        while (!stopping)
                        {
                            if (wakeEv.WaitOne(500))
                            {
                                if (!stopping && !form.IsDisposed)
                                {
                                    form.ShowAndActivate();
                                }
                            }
                        }
                    });
                    wakeThread.IsBackground = true;
                    wakeThread.Start();

                    Application.Run(form);
                    stopping = true;
                    wakeEv.Set();
                }
            }
            return 0;
        }
    }
}
