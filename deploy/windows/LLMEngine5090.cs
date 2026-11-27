using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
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

    internal sealed class ControlForm : Form
    {
        private readonly AppConfig _cfg;
        private readonly RouterController _ctrl;
        private readonly Icon _appIcon;
        private readonly NotifyIcon _tray;
        private readonly System.Windows.Forms.Timer _pollTimer;
        private readonly ToolStripMenuItem _miStatus;
        private readonly ToolStripMenuItem _miToggle;

        private readonly Label _lblBadge;
        private readonly Label _lblModel;
        private readonly Label _lblVram;
        private readonly Panel _vramBarFill;
        private readonly Panel _vramBarBg;
        private readonly Label _lblActionMsg;

        private readonly Button _btnStart;
        private readonly Button _btnStop;
        private readonly Button _btnOpenUi;
        private readonly Button _btnCopyApi;

        private readonly Button _btnInk;
        private readonly Button _btnQ38;
        private readonly Button _btnRaon;
        private readonly Button _btnUnload;

        private readonly ComboBox _cmbPreload;
        private readonly CheckBox _chkAutoStart;

        private bool _isOnline;
        private bool _busy;
        private bool _allowExit;
        private volatile bool _pollInFlight;

        public ControlForm(AppConfig cfg, RouterController ctrl, bool startMinimized)
        {
            _cfg = cfg;
            _ctrl = ctrl;

            _appIcon = LoadAppIcon();
            Text = "LLM Engine 5090";
            Icon = _appIcon;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(460, 404);
            BackColor = Color.FromArgb(18, 20, 26);
            ForeColor = Color.FromArgb(238, 241, 247);
            Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            // Header panel
            Panel header = new Panel();
            header.SetBounds(16, 14, 428, 66);
            header.BackColor = Color.FromArgb(26, 30, 40);
            Controls.Add(header);

            Label lblTitle = new Label();
            lblTitle.Text = "LLM Engine 5090";
            lblTitle.Font = new Font("Segoe UI", 13f, FontStyle.Bold);
            lblTitle.ForeColor = Color.White;
            lblTitle.SetBounds(14, 10, 250, 26);
            header.Controls.Add(lblTitle);

            Label lblSub = new Label();
            lblSub.Text = "RTX 5090 Blackwell Local Router  ·  :" + _cfg.Port;
            lblSub.Font = new Font("Segoe UI", 8.5f, FontStyle.Regular);
            lblSub.ForeColor = Color.FromArgb(156, 166, 184);
            lblSub.SetBounds(15, 38, 280, 20);
            header.Controls.Add(lblSub);

            _lblBadge = new Label();
            _lblBadge.Text = "CHECKING";
            _lblBadge.Font = new Font("Consolas", 9f, FontStyle.Bold);
            _lblBadge.TextAlign = ContentAlignment.MiddleCenter;
            _lblBadge.SetBounds(326, 19, 88, 28);
            _lblBadge.BackColor = Color.FromArgb(55, 62, 78);
            _lblBadge.ForeColor = Color.FromArgb(220, 226, 238);
            header.Controls.Add(_lblBadge);

            // Status / VRAM card
            Panel statusCard = new Panel();
            statusCard.SetBounds(16, 92, 428, 72);
            statusCard.BackColor = Color.FromArgb(26, 30, 40);
            Controls.Add(statusCard);

            _lblModel = new Label();
            _lblModel.Text = "활성 모델: 확인 중...";
            _lblModel.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            _lblModel.ForeColor = Color.FromArgb(236, 240, 248);
            _lblModel.SetBounds(14, 10, 240, 22);
            statusCard.Controls.Add(_lblModel);

            _lblVram = new Label();
            _lblVram.Text = "VRAM -- / 32.0 GiB";
            _lblVram.Font = new Font("Consolas", 9f, FontStyle.Regular);
            _lblVram.ForeColor = Color.FromArgb(168, 179, 198);
            _lblVram.TextAlign = ContentAlignment.TopRight;
            _lblVram.SetBounds(254, 12, 160, 20);
            statusCard.Controls.Add(_lblVram);

            _vramBarBg = new Panel();
            _vramBarBg.SetBounds(14, 42, 400, 14);
            _vramBarBg.BackColor = Color.FromArgb(40, 46, 60);
            statusCard.Controls.Add(_vramBarBg);

            _vramBarFill = new Panel();
            _vramBarFill.SetBounds(0, 0, 0, 14);
            _vramBarFill.BackColor = Color.FromArgb(56, 189, 248);
            _vramBarBg.Controls.Add(_vramBarFill);

            // Primary Start / Stop / UI buttons
            _btnStart = MakeButton("▶ 엔진 시작", 16, 176, 136, 38, Color.FromArgb(22, 163, 74), Color.White);
            _btnStart.Click += delegate { TriggerStartRouter(); };
            Controls.Add(_btnStart);

            _btnStop = MakeButton("■ 엔진 중지", 162, 176, 136, 38, Color.FromArgb(185, 28, 28), Color.White);
            _btnStop.Click += delegate { TriggerStopRouter(); };
            Controls.Add(_btnStop);

            _btnOpenUi = MakeButton("🌐 웹 UI", 308, 176, 136, 38, Color.FromArgb(37, 99, 235), Color.White);
            _btnOpenUi.Click += delegate { OpenBrowser(_ctrl.UiUrl); };
            Controls.Add(_btnOpenUi);

            // Quick Model Switch label
            Label lblQuick = new Label();
            lblQuick.Text = "빠른 모델 전환 / VRAM 제어";
            lblQuick.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
            lblQuick.ForeColor = Color.FromArgb(156, 166, 184);
            lblQuick.SetBounds(18, 224, 240, 18);
            Controls.Add(lblQuick);

            _btnInk = MakeButton("Inkling-2-Mini", 16, 246, 102, 32, Color.FromArgb(36, 42, 56), Color.FromArgb(232, 236, 244));
            _btnInk.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"inkling-2-mini\"}", "Inkling-2-Mini 로딩 중..."); };
            Controls.Add(_btnInk);

            _btnQ38 = MakeButton("Qwen3.8-27B", 124, 246, 102, 32, Color.FromArgb(36, 42, 56), Color.FromArgb(232, 236, 244));
            _btnQ38.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"qwen3.8-27b\"}", "Qwen3.8-27B 로딩 중..."); };
            Controls.Add(_btnQ38);

            _btnRaon = MakeButton("Raon-1-mini", 232, 246, 102, 32, Color.FromArgb(36, 42, 56), Color.FromArgb(232, 236, 244));
            _btnRaon.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini\"}", "Raon-1-mini 로딩 중..."); };
            Controls.Add(_btnRaon);

            _btnUnload = MakeButton("VRAM 해제", 340, 246, 104, 32, Color.FromArgb(52, 42, 44), Color.FromArgb(252, 165, 165));
            _btnUnload.Click += delegate { TriggerApiAction("/v1/router/unload", "{}", "VRAM 언로드 중..."); };
            Controls.Add(_btnUnload);

            // Settings Panel
            Panel cfgPanel = new Panel();
            cfgPanel.SetBounds(16, 290, 428, 72);
            cfgPanel.BackColor = Color.FromArgb(26, 30, 40);
            Controls.Add(cfgPanel);

            Label lblPre = new Label();
            lblPre.Text = "기본 시작 모델:";
            lblPre.ForeColor = Color.FromArgb(180, 190, 206);
            lblPre.SetBounds(12, 13, 102, 22);
            cfgPanel.Controls.Add(lblPre);

            _cmbPreload = new ComboBox();
            _cmbPreload.DropDownStyle = ComboBoxStyle.DropDownList;
            _cmbPreload.Items.AddRange(new object[] { "inkling-2-mini", "qwen3.8-27b", "raon-1-mini", "none" });
            _cmbPreload.SelectedItem = _cmbPreload.Items.Contains(_cfg.Preload) ? _cfg.Preload : "inkling-2-mini";
            _cmbPreload.BackColor = Color.FromArgb(36, 42, 56);
            _cmbPreload.ForeColor = Color.White;
            _cmbPreload.FlatStyle = FlatStyle.Flat;
            _cmbPreload.SetBounds(116, 10, 146, 24);
            _cmbPreload.SelectedIndexChanged += delegate
            {
                if (_cmbPreload.SelectedItem != null)
                {
                    _cfg.Preload = _cmbPreload.SelectedItem.ToString();
                    _cfg.Save();
                }
            };
            cfgPanel.Controls.Add(_cmbPreload);

            _btnCopyApi = MakeButton("API 복사", 272, 9, 70, 26, Color.FromArgb(38, 46, 62), Color.FromArgb(215, 224, 238));
            _btnCopyApi.Font = new Font("Segoe UI", 8.5f, FontStyle.Regular);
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

            Button btnLogs = MakeButton("로그", 348, 9, 68, 26, Color.FromArgb(38, 46, 62), Color.FromArgb(215, 224, 238));
            btnLogs.Font = new Font("Segoe UI", 8.5f, FontStyle.Regular);
            btnLogs.Click += delegate { ShowLogsDialog(); };
            cfgPanel.Controls.Add(btnLogs);

            _chkAutoStart = new CheckBox();
            _chkAutoStart.Text = "Windows 로그인 시 트레이로 자동 실행";
            _chkAutoStart.ForeColor = Color.FromArgb(200, 210, 226);
            _chkAutoStart.AutoSize = true;
            _chkAutoStart.Location = new Point(14, 44);
            _chkAutoStart.Checked = StartupManager.IsAutoStartEnabled();
            _chkAutoStart.CheckedChanged += delegate
            {
                StartupManager.SetAutoStart(_chkAutoStart.Checked);
                SetActionMessage(_chkAutoStart.Checked ? "Windows 자동 실행 활성화됨" : "Windows 자동 실행 해제됨");
            };
            cfgPanel.Controls.Add(_chkAutoStart);

            // Footer status + Exit button
            _lblActionMsg = new Label();
            _lblActionMsg.Text = "창을 닫으면 트레이에서 계속 실행됩니다.";
            _lblActionMsg.Font = new Font("Segoe UI", 8.3f, FontStyle.Regular);
            _lblActionMsg.ForeColor = Color.FromArgb(140, 152, 172);
            _lblActionMsg.SetBounds(18, 374, 305, 20);
            Controls.Add(_lblActionMsg);

            Button btnQuitAll = MakeButton("엔진 끄고 종료", 330, 369, 114, 26, Color.FromArgb(62, 34, 38), Color.FromArgb(252, 165, 165));
            btnQuitAll.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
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

            ToolStripMenuItem miInk = new ToolStripMenuItem("모델 전환: Inkling-2-Mini");
            miInk.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"inkling-2-mini\"}", "Inkling-2-Mini 로딩 중..."); };

            ToolStripMenuItem miQ38 = new ToolStripMenuItem("모델 전환: Qwen3.8-27B");
            miQ38.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"qwen3.8-27b\"}", "Qwen3.8-27B 로딩 중..."); };

            ToolStripMenuItem miRaon = new ToolStripMenuItem("모델 전환: Raon-1-mini");
            miRaon.Click += delegate { TriggerApiAction("/v1/router/preload", "{\"model\":\"raon-1-mini\"}", "Raon-1-mini 로딩 중..."); };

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
            menu.Items.Add(miRaon);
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

        private static Button MakeButton(string text, int x, int y, int w, int h, Color bg, Color fg)
        {
            Button b = new Button();
            b.Text = text;
            b.SetBounds(x, y, w, h);
            b.BackColor = bg;
            b.ForeColor = fg;
            b.FlatStyle = FlatStyle.Flat;
            b.FlatAppearance.BorderSize = 0;
            b.Cursor = Cursors.Hand;
            b.Font = new Font("Segoe UI", 9f, FontStyle.Bold);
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
            _btnRaon.Enabled = !busy;
            _btnUnload.Enabled = !busy;
            if (!string.IsNullOrEmpty(statusBadge))
            {
                _lblBadge.Text = statusBadge;
                _lblBadge.BackColor = Color.FromArgb(180, 120, 20);
                _lblBadge.ForeColor = Color.White;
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

                _lblBadge.Text = "LIVE";
                _lblBadge.BackColor = Color.FromArgb(22, 163, 74);
                _lblBadge.ForeColor = Color.White;
                _lblModel.Text = "활성 모델: " + act;
                _lblVram.Text = string.Format("VRAM {0:0.0} / {1:0.0} GiB", usedG, totG);

                double ratio = Math.Min(1.0, Math.Max(0.0, (double)st.VramUsedMb / Math.Max(st.VramTotalMb, 1)));
                _vramBarFill.Width = (int)(_vramBarBg.Width * ratio);
                _vramBarFill.BackColor = ratio > 0.90 ? Color.FromArgb(245, 158, 11) : Color.FromArgb(56, 189, 248);

                _btnStart.Text = "↻ 재시작";
                _btnStart.BackColor = Color.FromArgb(37, 99, 235);
                _miToggle.Text = "■ 엔진 중지";
                _miStatus.Text = string.Format("LIVE · {0} · {1:0.0}/{2:0.0} GiB", act, usedG, totG);

                string tip = string.Format("LLM Engine 5090 (:{0}) - {1} ({2:0.0}G)", _cfg.Port, act, usedG);
                if (tip.Length > 63) tip = tip.Substring(0, 63);
                _tray.Text = tip;
            }
            else
            {
                _lblBadge.Text = "OFFLINE";
                _lblBadge.BackColor = Color.FromArgb(72, 80, 96);
                _lblBadge.ForeColor = Color.FromArgb(220, 226, 236);
                _lblModel.Text = "활성 모델: 중지됨";
                _lblVram.Text = "VRAM 0.0 / 32.0 GiB";
                _vramBarFill.Width = 0;

                _btnStart.Text = "▶ 엔진 시작";
                _btnStart.BackColor = Color.FromArgb(22, 163, 74);
                _miToggle.Text = "▶ 엔진 시작";
                _miStatus.Text = "OFFLINE (클릭하여 시작)";
                _tray.Text = "LLM Engine 5090 (:" + _cfg.Port + ") - Offline";
            }
        }

        private void ShowLogsDialog()
        {
            Form f = new Form();
            f.Text = "LLM Engine 5090 Router Log";
            f.Icon = _appIcon;
            f.Size = new Size(760, 460);
            f.StartPosition = FormStartPosition.CenterParent;
            f.BackColor = Color.FromArgb(16, 18, 24);
            f.ForeColor = Color.FromArgb(220, 228, 240);

            TextBox tb = new TextBox();
            tb.Multiline = true;
            tb.ReadOnly = true;
            tb.ScrollBars = ScrollBars.Both;
            tb.WordWrap = false;
            tb.Dock = DockStyle.Fill;
            tb.BackColor = Color.FromArgb(12, 14, 18);
            tb.ForeColor = Color.FromArgb(196, 214, 236);
            tb.Font = new Font("Consolas", 9f);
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
        [STAThread]
        private static int Main(string[] args)
        {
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
