"""List available audio input and output devices."""
import pyaudio

p = pyaudio.PyAudio()

print("=" * 60)
print("AUDIO DEVICES")
print("=" * 60)

print("\n📥 INPUT DEVICES (Microphones):")
print("-" * 40)
for i in range(p.get_device_count()):
    info = p.get_device_info_by_index(i)
    if info["maxInputChannels"] > 0:
        default = " ⭐ DEFAULT" if i == p.get_default_input_device_info()["index"] else ""
        print(f"  [{i}] {info['name']}{default}")

print("\n📤 OUTPUT DEVICES (Speakers):")
print("-" * 40)
for i in range(p.get_device_count()):
    info = p.get_device_info_by_index(i)
    if info["maxOutputChannels"] > 0:
        default = " ⭐ DEFAULT" if i == p.get_default_output_device_info()["index"] else ""
        print(f"  [{i}] {info['name']}{default}")

print("\n" + "=" * 60)
print("Use the index number in main.py to select a device.")
print("Set to None to use the default device.")
print("=" * 60)

p.terminate()
