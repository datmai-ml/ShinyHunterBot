"""Hunt for shinies on live gameplay with the trained detector.

Loop: walk in the grass -> detect the encounter flash -> capture the same
60-frame clip used in training -> run the CNN -> flee if normal, or stop,
alert and save the clip if shiny.

    python scripts/hunt.py                                   # the real hunt
    python scripts/hunt.py --threshold 0.5 --max-encounters 200
    python scripts/hunt.py --location-type cave             # caves flash black, not white

Live evaluation (natural shinies are 1/8192, so measure the bot instead of waiting):
    python scripts/hunt.py --forced-shiny --no-stop --max-encounters 50   # recall: every one should be caught
    python scripts/hunt.py --no-stop --max-encounters 500                 # false alarms on natural encounters

--forced-shiny holds Right Shift (the forced-shiny cheat key used in data_collection.py),
so every encounter is a known shiny. --no-stop logs a detection and flees anyway, so a
run keeps going and the summary reports detected / missed / false alarms.
Stop any time with Esc (works while the emulator has focus), Ctrl+C in the terminal,
or the mouse-corner failsafe. Keys are released on every kind of exit.

Every encounter is logged to hunt_logs/encounters.csv (time, ground truth, shiny
probability, inference time, decision). A detected shiny's frames are saved to
hunt_logs/shiny_<time>/ along with a full screenshot.
"""
import argparse
import csv
import os
import time
from datetime import datetime

import cv2
import pydirectinput as pdi
import torch
from PIL import Image

import common
from dataset import build_transform
from model import ShinyDetector

LOG_DIR = os.path.join(common.REPO_ROOT, 'hunt_logs')
LOG_PATH = os.path.join(LOG_DIR, 'encounters.csv')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default=os.path.join(common.REPO_ROOT, 'shiny_detector.pth'),
                   help='trained weights (state_dict)')
    p.add_argument('--location-type', choices=common.LOCATION_TYPES, default='grass',
                   help='grass/water: encounter flash is white; cave: the screen goes fully black')
    p.add_argument('--intro-wait', type=float, default=common.BATTLE_INTRO_WAIT,
                   help=f'seconds of battle intro text before pressing Run (default {common.BATTLE_INTRO_WAIT}); '
                        'add ~1 s where weather text appears, e.g. Desert Resort')
    p.add_argument('--capture-delay', type=float, default=common.CAPTURE_DELAY,
                   help='seconds from the END of the encounter flash to the first captured frame; '
                        'use the same value the training data was collected with')
    p.add_argument('--threshold', type=float, default=0.5, help='shiny probability needed to stop')
    p.add_argument('--max-encounters', type=int, default=0, help='stop after N encounters (0 = no limit)')
    p.add_argument('--no-sound', action='store_true', help='skip the alert beeps')
    p.add_argument('--forced-shiny', action='store_true',
                   help='hold the forced-shiny cheat key: every encounter is a known shiny (live recall test)')
    p.add_argument('--no-stop', action='store_true',
                   help='log detections and keep hunting instead of stopping (live evaluation)')
    return p.parse_args()


class Hunter:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = build_transform()
        self.model = ShinyDetector().to(self.device)
        state = torch.load(args.model, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self._warm_up()

        self.truth = 'forced_shiny' if args.forced_shiny else 'natural'
        self.shift_is_held = False
        self.encounters = 0
        self.detections = 0
        self.inference_ms = []
        self.started_at = None
        os.makedirs(LOG_DIR, exist_ok=True)
        print(f"Loaded {args.model} on {self.device}")

    def still_running(self):
        return self.running

    @torch.no_grad()
    def _warm_up(self):
        """One dummy pass so the first real encounter's timing isn't inflated by CUDA start-up."""
        _, _, w, h = common.ROI_SPARKLE
        self.model(torch.zeros(1, common.FRAMES_PER_BATCH, 3, h, w, device=self.device))

    @torch.no_grad()
    def predict(self, frames):
        """Return (shiny probability, inference ms) for one 60-frame clip."""
        start = time.perf_counter()
        tensors = [self.transform(Image.fromarray(cv2.cvtColor(common.crop_roi(f), cv2.COLOR_BGR2RGB)))
                   for f in frames]
        clip = torch.stack(tensors).unsqueeze(0).to(self.device)  # (1, frames, C, H, W)
        prob = self.model(clip).item()
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        return prob, (time.perf_counter() - start) * 1000

    def log(self, prob, ms, decision):
        new_file = not os.path.exists(LOG_PATH)
        with open(LOG_PATH, 'a', newline='') as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(['time', 'encounter', 'location_type', 'truth',
                                 'shiny_prob', 'inference_ms', 'decision'])
            writer.writerow([datetime.now().isoformat(timespec='seconds'), self.encounters,
                             self.args.location_type, self.truth, f'{prob:.4f}', f'{ms:.1f}', decision])

    def save_shiny(self, frames):
        folder = os.path.join(LOG_DIR, f"shiny_{datetime.now().strftime('%Y%m%d-%H%M%S')}")
        os.makedirs(folder, exist_ok=True)
        for i, frame in enumerate(frames):
            cv2.imwrite(os.path.join(folder, f'frame_{i:03d}.png'), common.crop_roi(frame))
        cv2.imwrite(os.path.join(folder, 'screenshot.png'), common.capture_screen())
        return folder

    def alert(self):
        if self.args.no_sound:
            return
        try:
            import winsound
            for _ in range(5):
                winsound.Beep(1200, 300)
                time.sleep(0.15)
        except Exception:
            print('\a' * 3)

    def summary(self):
        if not self.started_at:
            return
        hours = (time.time() - self.started_at) / 3600
        print("\n=== HUNT SUMMARY ===")
        print(f"Encounters: {self.encounters}")
        if hours > 0:
            print(f"Encounters/hour: {self.encounters / hours:.0f}")
        if self.inference_ms:
            avg = sum(self.inference_ms) / len(self.inference_ms)
            print(f"Avg inference per encounter: {avg:.1f} ms ({self.device})")
        if self.args.forced_shiny:
            print(f"Forced shinies detected: {self.detections}/{self.encounters} "
                  f"(missed: {self.encounters - self.detections})")
        else:
            print(f"Shiny detections: {self.detections}/{self.encounters} "
                  f"(at 1/8192 odds, any of these is almost surely a false alarm: check the saved clips)")
        print(f"Log: {LOG_PATH}")

    def hold_cheat_key(self):
        """In --forced-shiny mode keep Right Shift held, as data_collection.py does in shiny mode."""
        if self.args.forced_shiny and not self.shift_is_held:
            pdi.keyDown('shiftright')
            self.shift_is_held = True
            time.sleep(0.1)

    def run(self):
        mode = "FORCED-SHINY test" if self.args.forced_shiny else "natural hunt"
        print(f"Mode: {mode}{' (no-stop evaluation)' if self.args.no_stop else ''}, "
              f"location type: {self.args.location_type}. Starting in 3 seconds...")
        time.sleep(3)
        common.focus_emulator()
        self.started_at = time.time()

        while self.running:
            if self.args.max_encounters and self.encounters >= self.args.max_encounters:
                print(f"\nReached {self.args.max_encounters} encounters.")
                break

            self.hold_cheat_key()
            common.walk_step(self.still_running)
            if not self.running or not common.encounter_started(self.args.location_type):
                continue

            pdi.keyUp('z')
            self.encounters += 1
            frames = common.capture_encounter_frames(self.args.location_type, self.still_running,
                                                     verbose=False, capture_delay=self.args.capture_delay)
            if len(frames) < common.FRAMES_PER_BATCH:
                continue

            prob, ms = self.predict(frames)
            self.inference_ms.append(ms)
            is_shiny = prob >= self.args.threshold
            self.log(prob, ms, 'shiny' if is_shiny else 'flee')
            print(f"[#{self.encounters}] shiny prob {prob:.3f} | {ms:.0f} ms | "
                  f"{'SHINY!' if is_shiny else 'normal, fleeing'}")

            if is_shiny:
                self.detections += 1
                if self.args.no_stop:
                    self.save_shiny(frames)  # keep the clip so false alarms can be inspected
                    common.flee_battle(self.args.intro_wait)
                    continue
                common.release_all_keys(verbose=False)
                self.shift_is_held = False
                folder = self.save_shiny(frames)
                print(f"\n*** SHINY DETECTED after {self.encounters} encounters ***")
                print(f"Clip saved to {folder}. The battle is left open: catch it!")
                self.alert()
                break

            common.flee_battle(self.args.intro_wait)


if __name__ == '__main__':
    hunter = Hunter(parse_args())
    common.install_panic_key(on_panic=hunter.summary)  # Esc = emergency stop
    try:
        hunter.run()
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).")
    except pdi.FailSafeException:
        print("\nStopped (mouse moved to the corner).")
    finally:
        hunter.running = False
        common.release_all_keys(verbose=False)
        hunter.summary()
