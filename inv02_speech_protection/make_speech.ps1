# Generates test speech (16 kHz mono 16-bit) with the built-in Windows voices.
# Synthetic speech is cleaner than real voices; replace with real recordings later.
Add-Type -AssemblyName System.Speech
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$text = @(
  "Good morning, thank you for calling. How can I help you today?",
  "I would like to reschedule my appointment from Tuesday to Thursday afternoon.",
  "Please confirm your date of birth and the first line of your address.",
  "The quick decision was to postpone the meeting until the budget is approved.",
  "She asked whether the interpreter could join the call at three fifteen.",
  "Several patients reported that the pharmacy closed earlier than expected.",
  "If the connection drops, we will call you back within five minutes.",
  "Strong winds and heavy rain are expected across the northern region tonight.",
  "Could you spell your last name slowly, one letter at a time?",
  "Thank you for your patience. Your request has been submitted successfully."
) -join " "
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($v in @("Microsoft David Desktop", "Microsoft Zira Desktop")) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SelectVoice($v)
  $name = ($v -split " ")[1].ToLower()
  $s.SetOutputToWaveFile((Join-Path $dir "speech_$name.wav"), $fmt)
  $s.Speak($text)
  $s.Dispose()
}
