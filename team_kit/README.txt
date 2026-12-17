HINDSIGHT NETWORK TEST - about 10 minutes

What it does
  Sends small packets to our test server, like a voice call (about 75 kbit/s),
  and records how late or lost they arrive. This helps build better real-time calling.
  It collects NO names, Wi-Fi names, passwords, files or browsing data.

What you need
  - A Windows PC
  - Python 3 (if missing, the kit tells you how to install it)
  - About 10 minutes, during the test window you were given

Steps
  1. Unzip this folder anywhere (e.g. Desktop).
  2. Open PowerShell in this folder and run (values from the person running the server):
       .\RUN_ME.bat -Server <server IP> -Key <key>
  3. Type the number for how you are connected (Wi-Fi, cable, hotspot...).
  4. Keep using your PC normally. Avoid big downloads/uploads or video
     streaming during the test.
  5. When it says "Done", send back the zip file from your Desktop
     (named netprobe_<something>.zip).

If it says the server did not answer
  The test window may be closed. Send the label it shows to the person
  who gave you this kit.

Bonus (very useful): run it a second time on a different connection,
for example your phone hotspot, or in a different room.
