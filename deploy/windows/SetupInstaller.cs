using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace LLMEngine5090Setup
{
    internal static class InstallerCore
    {
        public const string AppId = "LLMEngine5090";
        public const string AppName = "LLM Engine 5090";
        public const string AppVersion = "1.0.0";
        public const string Publisher = "LLM Engine 5090 (RTX 5090 Local)";

        public static string InstallDir
        {
            get
            {
                return Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "Programs", "LLM-Engine-5090");
            }
        }

        public static string InstalledExe { get { return Path.Combine(InstallDir, "LLMEngine5090.exe"); } }
        public static string InstalledIcon { get { return Path.Combine(InstallDir, "llm-engine-5090.ico"); } }
        public static string InstalledUninstaller { get { return Path.Combine(InstallDir, "Uninstall.exe"); } }
        public static string StartMenuDir
        {
            get
            {
                return Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                    AppName);
            }
        }
        public static string DesktopShortcut
        {
            get
            {
                return Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                    AppName + ".lnk");
            }
        }
        public static string LegacyStartMenuShortcut
        {
            get
            {
                return Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                    AppName + ".lnk");
            }
        }

        private const string UninstallRegPath = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\" + AppId;
        private const string RunRegPath = @"Software\Microsoft\Windows\CurrentVersion\Run";

        public static void StopExistingProcesses(bool stopRouter)
        {
            if (stopRouter && File.Exists(InstalledExe))
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo(InstalledExe, "--stop");
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    using (Process p = Process.Start(psi))
                    {
                        if (p != null) p.WaitForExit(10000);
                    }
                }
                catch { }
            }

            // Kill any running LLMEngine5090.exe UI wrapper (not ourselves)
            int myPid = Process.GetCurrentProcess().Id;
            try
            {
                Process[] procs = Process.GetProcessesByName("LLMEngine5090");
                for (int i = 0; i < procs.Length; i++)
                {
                    if (procs[i].Id != myPid)
                    {
                        try { procs[i].Kill(); procs[i].WaitForExit(3000); } catch { }
                    }
                }
            }
            catch { }

            // Stop legacy PowerShell tray script if running
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "powershell.exe";
                psi.Arguments = "-NoProfile -WindowStyle Hidden -Command \"Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*LLM-Engine-5090-Tray.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }\"";
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                using (Process p = Process.Start(psi))
                {
                    if (p != null) p.WaitForExit(5000);
                }
            }
            catch { }
        }

        private static void ExtractResource(string resName, string outPath)
        {
            Assembly asm = Assembly.GetExecutingAssembly();
            using (Stream s = asm.GetManifestResourceStream(resName))
            {
                if (s == null) throw new Exception("Embedded resource missing: " + resName);
                using (FileStream fs = new FileStream(outPath, FileMode.Create, FileAccess.Write))
                {
                    s.CopyTo(fs);
                }
            }
        }

        private static void CreateShortcut(string lnkPath, string targetPath, string args, string workDir, string iconPath, string desc)
        {
            string dir = Path.GetDirectoryName(lnkPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            object shell = Activator.CreateInstance(shellType);
            object sc = shellType.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { lnkPath });
            Type scType = sc.GetType();
            scType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, sc, new object[] { targetPath });
            scType.InvokeMember("Arguments", BindingFlags.SetProperty, null, sc, new object[] { args });
            scType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, sc, new object[] { workDir });
            scType.InvokeMember("IconLocation", BindingFlags.SetProperty, null, sc, new object[] { iconPath + ",0" });
            scType.InvokeMember("Description", BindingFlags.SetProperty, null, sc, new object[] { desc });
            scType.InvokeMember("Save", BindingFlags.InvokeMethod, null, sc, null);
        }

        public static void Install(bool createDesktop, bool autoStart, bool launchAfter)
        {
            StopExistingProcesses(false);
            Directory.CreateDirectory(InstallDir);

            ExtractResource("LLMEngine5090.exe", InstalledExe);
            ExtractResource("llm-engine-5090.ico", InstalledIcon);

            // Copy setup executable itself as Uninstall.exe (unless already running from Uninstall.exe)
            string myExe = Application.ExecutablePath;
            if (!string.Equals(Path.GetFullPath(myExe), Path.GetFullPath(InstalledUninstaller), StringComparison.OrdinalIgnoreCase))
            {
                File.Copy(myExe, InstalledUninstaller, true);
            }

            // Clean up legacy root Start Menu shortcut
            try { if (File.Exists(LegacyStartMenuShortcut)) File.Delete(LegacyStartMenuShortcut); } catch { }

            // Start Menu folder shortcuts
            Directory.CreateDirectory(StartMenuDir);
            CreateShortcut(
                Path.Combine(StartMenuDir, "LLM Engine 5090.lnk"),
                InstalledExe, "", InstallDir, InstalledIcon,
                "LLM Engine 5090 제어판 및 트레이 실행");
            CreateShortcut(
                Path.Combine(StartMenuDir, "LLM Engine 5090 중지.lnk"),
                InstalledExe, "--stop", InstallDir, InstalledIcon,
                "LLM Engine 5090 라우터 즉시 중지");
            CreateShortcut(
                Path.Combine(StartMenuDir, "LLM Engine 5090 제거.lnk"),
                InstalledUninstaller, "--uninstall", InstallDir, InstalledIcon,
                "LLM Engine 5090 프로그램 제거");

            if (createDesktop)
            {
                CreateShortcut(
                    DesktopShortcut,
                    InstalledExe, "", InstallDir, InstalledIcon,
                    "LLM Engine 5090 · RTX 5090 로컬 LLM 제어판");
            }

            // Windows Add/Remove Programs (Apps & Features) registration
            long sizeKb = 0;
            try
            {
                sizeKb = (new FileInfo(InstalledExe).Length + new FileInfo(InstalledIcon).Length + new FileInfo(InstalledUninstaller).Length) / 1024;
            }
            catch { }

            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallRegPath))
            {
                key.SetValue("DisplayName", AppName);
                key.SetValue("DisplayVersion", AppVersion);
                key.SetValue("Publisher", Publisher);
                key.SetValue("InstallLocation", InstallDir);
                key.SetValue("DisplayIcon", InstalledExe + ",0");
                key.SetValue("UninstallString", "\"" + InstalledUninstaller + "\" --uninstall");
                key.SetValue("QuietUninstallString", "\"" + InstalledUninstaller + "\" --uninstall --quiet");
                key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                key.SetValue("EstimatedSize", (int)Math.Max(sizeKb, 256), RegistryValueKind.DWord);
            }

            // Optional startup at Windows login
            using (RegistryKey runKey = Registry.CurrentUser.OpenSubKey(RunRegPath, true))
            {
                if (runKey != null)
                {
                    if (autoStart) runKey.SetValue(AppId, "\"" + InstalledExe + "\" --minimized");
                    else if (runKey.GetValue(AppId) != null) runKey.DeleteValue(AppId, false);
                }
            }

            if (launchAfter)
            {
                ProcessStartInfo psi = new ProcessStartInfo(InstalledExe);
                psi.WorkingDirectory = InstallDir;
                psi.UseShellExecute = true;
                Process.Start(psi);
            }
        }

        public static void Uninstall()
        {
            StopExistingProcesses(true);

            try { if (File.Exists(DesktopShortcut)) File.Delete(DesktopShortcut); } catch { }
            try { if (File.Exists(LegacyStartMenuShortcut)) File.Delete(LegacyStartMenuShortcut); } catch { }
            try { if (Directory.Exists(StartMenuDir)) Directory.Delete(StartMenuDir, true); } catch { }

            try
            {
                using (RegistryKey runKey = Registry.CurrentUser.OpenSubKey(RunRegPath, true))
                {
                    if (runKey != null && runKey.GetValue(AppId) != null) runKey.DeleteValue(AppId, false);
                }
            }
            catch { }

            try { Registry.CurrentUser.DeleteSubKeyTree(UninstallRegPath, false); } catch { }

            // Delete install files (if running from Uninstall.exe inside InstallDir, schedule self-delete via cmd)
            string myExe = Path.GetFullPath(Application.ExecutablePath);
            string instFull = Path.GetFullPath(InstallDir);
            if (myExe.StartsWith(instFull, StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = "cmd.exe";
                    psi.Arguments = string.Format("/c ping 127.0.0.1 -n 3 > nul & rd /s /q \"{0}\"", instFull);
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.WindowStyle = ProcessWindowStyle.Hidden;
                    Process.Start(psi);
                }
                catch { }
            }
            else
            {
                try { if (Directory.Exists(instFull)) Directory.Delete(instFull, true); } catch { }
            }
        }
    }

    internal sealed class SetupForm : Form
    {
        private readonly CheckBox _chkDesktop;
        private readonly CheckBox _chkAutoStart;
        private readonly CheckBox _chkLaunch;
        private readonly Button _btnInstall;
        private readonly Button _btnUninstall;
        private readonly Label _lblStatus;

        public SetupForm(bool uninstallMode)
        {
            Text = uninstallMode ? "LLM Engine 5090 제거" : "LLM Engine 5090 설치";
            try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); } catch { }
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(440, 278);
            BackColor = Color.FromArgb(18, 20, 26);
            ForeColor = Color.FromArgb(236, 240, 248);
            Font = new Font("Segoe UI", 9.5f);

            Label lblTitle = new Label();
            lblTitle.Text = uninstallMode ? "LLM Engine 5090 제거" : "LLM Engine 5090 Windows 설치";
            lblTitle.Font = new Font("Segoe UI", 13.5f, FontStyle.Bold);
            lblTitle.ForeColor = Color.White;
            lblTitle.SetBounds(20, 18, 400, 28);
            Controls.Add(lblTitle);

            Label lblDesc = new Label();
            lblDesc.Text = uninstallMode
                ? "실행 중인 로컬 LLM 라우터를 중지하고 설치된 앱과 바로가기를 모두 제거합니다.\n(WSL2 모델 파일 및 엔진 소스는 삭제되지 않습니다.)"
                : "설치 경로: " + InstallerCore.InstallDir + "\nWindows 앱 및 기능 등록 + 시작 메뉴/트레이 원클릭 제어를 설치합니다.";
            lblDesc.ForeColor = Color.FromArgb(166, 178, 198);
            lblDesc.SetBounds(20, 52, 400, 44);
            Controls.Add(lblDesc);

            _chkDesktop = new CheckBox();
            _chkDesktop.Text = "바탕화면에 LLM Engine 5090 바로가기 만들기";
            _chkDesktop.Checked = true;
            _chkDesktop.AutoSize = true;
            _chkDesktop.Location = new Point(22, 108);
            _chkDesktop.Visible = !uninstallMode;
            Controls.Add(_chkDesktop);

            _chkAutoStart = new CheckBox();
            _chkAutoStart.Text = "Windows 로그인 시 트레이로 자동 실행";
            _chkAutoStart.Checked = false;
            _chkAutoStart.AutoSize = true;
            _chkAutoStart.Location = new Point(22, 136);
            _chkAutoStart.Visible = !uninstallMode;
            Controls.Add(_chkAutoStart);

            _chkLaunch = new CheckBox();
            _chkLaunch.Text = "설치 후 바로 LLM Engine 5090 실행";
            _chkLaunch.Checked = true;
            _chkLaunch.AutoSize = true;
            _chkLaunch.Location = new Point(22, 164);
            _chkLaunch.Visible = !uninstallMode;
            Controls.Add(_chkLaunch);

            _lblStatus = new Label();
            _lblStatus.Text = "";
            _lblStatus.ForeColor = Color.FromArgb(110, 231, 183);
            _lblStatus.SetBounds(20, 196, 400, 22);
            Controls.Add(_lblStatus);

            _btnInstall = new Button();
            _btnInstall.Text = "설치 (Install)";
            _btnInstall.SetBounds(20, 226, 190, 36);
            _btnInstall.BackColor = Color.FromArgb(37, 99, 235);
            _btnInstall.ForeColor = Color.White;
            _btnInstall.FlatStyle = FlatStyle.Flat;
            _btnInstall.FlatAppearance.BorderSize = 0;
            _btnInstall.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            _btnInstall.Visible = !uninstallMode;
            _btnInstall.Click += delegate { RunInstall(); };
            Controls.Add(_btnInstall);

            _btnUninstall = new Button();
            _btnUninstall.Text = uninstallMode ? "제거 진행 (Uninstall)" : "기존 설치 제거";
            _btnUninstall.SetBounds(uninstallMode ? 20 : 226, 226, 194, 36);
            _btnUninstall.BackColor = Color.FromArgb(153, 27, 27);
            _btnUninstall.ForeColor = Color.White;
            _btnUninstall.FlatStyle = FlatStyle.Flat;
            _btnUninstall.FlatAppearance.BorderSize = 0;
            _btnUninstall.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            _btnUninstall.Click += delegate { RunUninstall(); };
            Controls.Add(_btnUninstall);
        }

        private void RunInstall()
        {
            _btnInstall.Enabled = false;
            _btnUninstall.Enabled = false;
            _lblStatus.Text = "설치 중...";
            bool desk = _chkDesktop.Checked;
            bool auto = _chkAutoStart.Checked;
            bool launch = _chkLaunch.Checked;
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    InstallerCore.Install(desk, auto, launch);
                    BeginInvoke((MethodInvoker)delegate
                    {
                        MessageBox.Show(this, "LLM Engine 5090 설치가 완료되었습니다.", "설치 완료", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        Close();
                    });
                }
                catch (Exception ex)
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        _btnInstall.Enabled = true;
                        _btnUninstall.Enabled = true;
                        _lblStatus.Text = "설치 오류";
                        MessageBox.Show(this, "설치 중 오류가 발생했습니다:\n" + ex.Message, "오류", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    });
                }
            });
        }

        private void RunUninstall()
        {
            _btnInstall.Enabled = false;
            _btnUninstall.Enabled = false;
            _lblStatus.Text = "제거 중...";
            ThreadPool.QueueUserWorkItem(delegate
            {
                try
                {
                    InstallerCore.Uninstall();
                    BeginInvoke((MethodInvoker)delegate
                    {
                        MessageBox.Show(this, "LLM Engine 5090이 제거되었습니다.", "제거 완료", MessageBoxButtons.OK, MessageBoxIcon.Information);
                        Close();
                    });
                }
                catch (Exception ex)
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        _btnInstall.Enabled = true;
                        _btnUninstall.Enabled = true;
                        _lblStatus.Text = "제거 오류";
                        MessageBox.Show(this, "제거 중 오류가 발생했습니다:\n" + ex.Message, "오류", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    });
                }
            });
        }
    }

    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            bool doInstall = false;
            bool doUninstall = false;
            bool quiet = false;
            bool autoStart = false;
            bool launch = false;
            bool noDesktop = false;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i].ToLowerInvariant();
                if (a == "--install") doInstall = true;
                else if (a == "--uninstall") doUninstall = true;
                else if (a == "--quiet" || a == "/s" || a == "-q") quiet = true;
                else if (a == "--autostart") autoStart = true;
                else if (a == "--launch") launch = true;
                else if (a == "--no-desktop") noDesktop = true;
            }

            if (doInstall && quiet)
            {
                InstallerCore.Install(!noDesktop, autoStart, launch);
                return 0;
            }
            if (doUninstall && quiet)
            {
                InstallerCore.Uninstall();
                return 0;
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm(doUninstall));
            return 0;
        }
    }
}
