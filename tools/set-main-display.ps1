# Make a display the main one, keeping the layout (SetDisplayConfig; the older ChangeDisplaySettingsEx fails on the Mi Monitor).
# List: .\tools\set-main-display.ps1   Set: .\tools\set-main-display.ps1 "\\.\DISPLAY1"
# DISPLAY1 = laptop panel (iGPU), DISPLAY6 = Mi Monitor on HDMI (dGPU), as of 2026-12-15. See GOTCHAS.md.
param([string]$Target)
Add-Type @'
using System; using System.Runtime.InteropServices;
public class SDC {
 [StructLayout(LayoutKind.Sequential)] public struct LUID { public uint Low; public int High; }
 [StructLayout(LayoutKind.Sequential)] public struct PATH_SOURCE { public LUID adapterId; public uint id; public uint modeInfoIdx; public uint statusFlags; }
 [StructLayout(LayoutKind.Sequential)] public struct RATIONAL { public uint n, d; }
 [StructLayout(LayoutKind.Sequential)] public struct PATH_TARGET { public LUID adapterId; public uint id; public uint modeInfoIdx; public uint outputTechnology; public uint rotation; public uint scaling; public RATIONAL refreshRate; public uint scanLineOrdering; public int targetAvailable; public uint statusFlags; }
 [StructLayout(LayoutKind.Sequential)] public struct PATH_INFO { public PATH_SOURCE sourceInfo; public PATH_TARGET targetInfo; public uint flags; }
 [StructLayout(LayoutKind.Sequential)] public struct POINTL { public int x, y; }
 [StructLayout(LayoutKind.Explicit, Size=64)] public struct MODE_INFO {
  [FieldOffset(0)] public uint infoType; [FieldOffset(4)] public uint id; [FieldOffset(8)] public LUID adapterId;
  [FieldOffset(16)] public uint srcWidth; [FieldOffset(20)] public uint srcHeight; [FieldOffset(24)] public uint srcFormat; [FieldOffset(28)] public POINTL position; }
 [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] public struct SOURCE_NAME { public uint type, size; public LUID adapterId; public uint id; [MarshalAs(UnmanagedType.ByValTStr, SizeConst=32)] public string viewGdiDeviceName; }
 [DllImport("user32.dll")] public static extern int GetDisplayConfigBufferSizes(uint f, out uint np, out uint nm);
 [DllImport("user32.dll")] public static extern int QueryDisplayConfig(uint f, ref uint np, [Out] PATH_INFO[] p, ref uint nm, [Out] MODE_INFO[] m, IntPtr t);
 [DllImport("user32.dll")] public static extern int SetDisplayConfig(uint np, [In] PATH_INFO[] p, uint nm, [In] MODE_INFO[] m, uint f);
 [DllImport("user32.dll")] public static extern int DisplayConfigGetDeviceInfo(ref SOURCE_NAME r);
}
'@
[uint32]$np=0; [uint32]$nm=0
[void][SDC]::GetDisplayConfigBufferSizes(2,[ref]$np,[ref]$nm)
$p = New-Object SDC+PATH_INFO[] $np; $m = New-Object SDC+MODE_INFO[] $nm
"query: " + [SDC]::QueryDisplayConfig(2,[ref]$np,$p,[ref]$nm,$m,[IntPtr]::Zero)
$tgt=$null
for ($i=0; $i -lt $np; $i++) {
  $s=$p[$i].sourceInfo; $q=New-Object SDC+SOURCE_NAME; $q.type=1; $q.size=[Runtime.InteropServices.Marshal]::SizeOf($q); $q.adapterId=$s.adapterId; $q.id=$s.id
  [void][SDC]::DisplayConfigGetDeviceInfo([ref]$q); $mi=$m[$s.modeInfoIdx]
  "{0} pos={1},{2}" -f $q.viewGdiDeviceName,$mi.position.x,$mi.position.y
  if ($q.viewGdiDeviceName -eq $Target) { $tgt=$mi.position }
}
if (-not $Target) { return }
for ($j=0; $j -lt $nm; $j++) { if ($m[$j].infoType -eq 1) { $e=$m[$j]; $pt=$e.position; $pt.x -= $tgt.x; $pt.y -= $tgt.y; $e.position=$pt; $m[$j]=$e } }
"set: " + [SDC]::SetDisplayConfig($np,$p,$nm,$m, 0x80 -bor 0x20 -bor 0x200)
