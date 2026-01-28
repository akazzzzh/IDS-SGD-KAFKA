import subprocess
import time
from colorama import Fore, Style, init

# Initialize colorama for colored output
init(autoreset=True)

# ✅ Change this to your active network interface number from `tshark -D`
INTERFACE = "3"  # Wi-Fi

# 🕒 Capture duration in seconds
CAPTURE_DURATION = 60  # change if you want longer capture

# Tshark command to capture live traffic (Windows-compatible)
cmd = [
    "tshark", "-i", INTERFACE, "-T", "fields",
    "-e", "frame.time",
    "-e", "ip.src",
    "-e", "ip.dst",
    "-e", "ip.proto",
    "-e", "tcp.srcport",
    "-e", "tcp.dstport",
    "-e", "frame.len",
    "-e", "tcp.flags",
    "-Y", "ip"
]

print(Fore.YELLOW + f"[*] Starting live capture on interface {INTERFACE} for {CAPTURE_DURATION} seconds...\n")
print(Fore.CYAN + "Press Ctrl+C to stop early.\n")

# Run tshark process
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

# Timer start
start_time = time.time()

try:
    for line in proc.stdout:
        # Stop if duration exceeds CAPTURE_DURATION
        if time.time() - start_time > CAPTURE_DURATION:
            print(Fore.RED + "\n[!] Capture time finished.")
            proc.terminate()
            break

        parts = line.strip().split("\t")
        if len(parts) < 8:
            continue

        timestamp, src, dst, proto, sport, dport, length, flags = parts

        # Display formatted colored output
        print(f"{Fore.MAGENTA}Timestamp:{Style.RESET_ALL} {timestamp}")
        print(f"{Fore.MAGENTA}Source IP:{Style.RESET_ALL} {src}")
        print(f"{Fore.MAGENTA}Destination IP:{Style.RESET_ALL} {dst}")
        print(f"{Fore.MAGENTA}Protocol:{Style.RESET_ALL} {Fore.CYAN}{proto}")
        print(f"{Fore.MAGENTA}Source Port:{Style.RESET_ALL} {sport}")
        print(f"{Fore.MAGENTA}Destination Port:{Style.RESET_ALL} {dport}")
        print(f"{Fore.MAGENTA}Length:{Style.RESET_ALL} {length} {Fore.CYAN}bytes")
        print(f"{Fore.MAGENTA}Flags:{Style.RESET_ALL} {Fore.CYAN}{flags}\n")

except KeyboardInterrupt:
    print(Fore.RED + "\n[!] Capture stopped by user.")
    proc.terminate()

print(Fore.GREEN + "\n[*] Capture session ended.")
