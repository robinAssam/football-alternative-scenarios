/** How the two scores in the table are worked out, in short. */
export function Explanation() {
  return (
    <section className="explanation" aria-labelledby="explanation-title">
      <h2 id="explanation-title">How the scores are calculated</h2>
      <div>
        <h3>Safety (1 to 99)</h3>
        <p>How likely is the team to keep the ball?</p>
        <ol>
          <li>
            The model estimates the chance that the pass arrives. It looks at which team would reach the ball first, and
            how close defenders are to its path.
          </li>
          <li>
            That chance is compared with 3,016 passes from real matches. A score of 80 means at least as safe as 80% of
            them.
          </li>
          <li>
            A pass is suggested if it is clearly safer than the real one: it scores at least 10 points more, as smaller gaps can come from errors
            in the positions. The teammate must be onside, with no defender within 1 m of the ball's path. The safest
            suggestion has the highest safety; the highest value one is worth the most.
          </li>
        </ol>
      </div>
      <div>
        <h3>Worth (goals per 100 passes)</h3>
        <p>Does the pass help the team score?</p>
        <p className="formula">
          chance it arrives × your team's threat there
          <br />− chance it is lost × the opponent's threat there
        </p>
        <p>
          Threat is how often a team soon scores with the ball in that part of the pitch, counted from 380 Premier League
          matches. It is higher near the opponent's goal.
        </p>
      </div>
    </section>
  );
}
