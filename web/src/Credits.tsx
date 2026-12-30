import type { Clip } from "./api";
import statsbomb from "./assets/statsbomb.png";

/** Who made the data. The licences ask for this, so it is always in view. */
export function Credits({ clip }: { clip: Clip }) {
  return (
    <footer>
      <p>
        <strong>Match video and data:</strong> <a href="https://huggingface.co/datasets/atomscott/soccertrack-v2">SoccerTrack v2</a> by
        Atom Scott, Ikuma Uchida, Kento Kuroda, Yufi Kim and Keisuke Fujii (<a href="https://arxiv.org/abs/2508.01802">paper</a>),
        used under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Changes: cut to 25 seconds, made
        smaller, and converted to this page's format.{" "}
        {clip.positions === "labels"
          ? "The ball's path is estimated between passes."
          : "The positions shown are our own tracking of the video, corrected by hand. The passes are the dataset's."}
      </p>
      <p>
        <strong>Worth:</strong> calculated from <a href="https://github.com/statsbomb/open-data">StatsBomb open data</a>.{" "}
        <strong>Safety:</strong> based on <a href="https://github.com/metrica-sports/sample-data">Metrica Sports' sample data</a>.{" "}
        <strong>Player detection:</strong> <a href="https://github.com/roboflow/rf-detr">RF-DETR</a> by Roboflow.
      </p>
      <a className="logo" href="https://statsbomb.com">
        <img src={statsbomb} alt="StatsBomb" height="24" />
      </a>
    </footer>
  );
}
