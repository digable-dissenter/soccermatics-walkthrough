import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Installing Streamlit & Twelve")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Installing Streamlit & The Twelve Platform")

st.markdown(
    """
    The advantage of programming in Python, as opposed to using Tableau or Excel, is that a wider range of different analyses becomes possible. There is greater flexibility both in the machine learning tools you can use and the models you can build. A disadvantage is that we haven't provided a way for end users to interact with the analyses we have done.

    It is here that Streamlit comes in. As their website says: *Streamlit turns data scripts into shareable web apps in minutes. All in pure Python. No front-end experience required.*

    For our purposes, we can use it to turn our analytics outputs into easy-to-use webpages for scouts, players, coaches, fans and the board.

    ## The Twelve Platform

    Twelve Football have made a set of their tools available to get you started. You can download these via GitHub here: [twelve-st-community](https://github.com/twelvefootball/twelve-st-community.git). Download this first.

    You should then create a Python environment by first going into Anaconda and opening a terminal. Then change directory to the `twelve-st-community` folder, and set up an environment by running:
    """
)

st.code(
    """
conda create --name streamlit_env python=3.9
conda activate streamlit_env
conda install pip
pip install -r requirements.txt
    """,
    language="bash",
)

st.markdown(
    """
    Now if you run
    """
)

st.code("streamlit run app.py", language="bash")

st.markdown(
    """
    The app will appear. We ask that when you use this tool, you acknowledge the usage by leaving the Twelve logo on your visualisations and follow the style as much as possible.

    ### Code editor

    To work through the code, you should download a code editor, either Visual Studio Code or PyCharm. For projects like this, these tools are easier to use than Spyder or Python notebooks.

    ### Twelve credentials

    This Streamlit app won't work unless you have credentials for the Twelve API. We provide this access to people on the Soccermatics Pro course only. If you work for a football club and would like to trial this, please get in touch.

    You then need to make a folder called `.streamlit` and a file `secrets.toml` which contains the text:
    """
)

st.code(
    """
TWELVE_USERNAME = "PROVIDED TO YOU"
TWELVE_PASSWORD = "PROVIDED TO YOU"
TWELVE_API = "https://api.twelve.football"
TWELVE_BLOB = "https://twelve.blob.core.windows.net"
    """,
    language="toml",
)

st.markdown(
    """
    Having this access will allow you to build apps which run online directly through the Twelve API.

    ### Using with Wyscout data

    It is possible to use the applications locally with free Wyscout data. To do this you need to write functions to load in dataframes of matches and passes, which will replace, for example:
    """
)

st.code(
    """
twelve.app_get_matches(selected_competition_id)
twelve.get_match_passes(selected_match_id)
    """,
    language="python",
)

st.markdown(
    """
    See [Working with Wyscout Data](pages/02b_Working_with_Wyscout_Data.py) for hints on how you might do this.

    ---

    ## Twelve Visualisations

    In this video, we look through some of the Twelve community code. This provides functionality for picking a season, a match, and making basic plots of shots, passes, etc.

    [Watch on YouTube](https://youtu.be/KAI_tmq6SDs)

    Below is the code from the example `davids_first_streamlit.py` covered in the video.

    We define one function for creating the sidebar. This calls the Twelve API to get the competitions, then uses `st.sidebar` to create the sidebar on the left.
    """
)

st.code(
    """
def sidebar_select_competition():
    # Single selector for competition
    competitions = twelve.competitions()
    selected_competition_id = st.sidebar.selectbox(
        "Competition", competitions, format_func=lambda x: competitions[x]
    )
    return competitions, selected_competition_id


# Use default settings
create_default_configs()

st.header("David plots passes")

# Sidebar menu
competitions, selected_competition_id = sidebar_select_competition()
    """,
    language="python",
)

st.markdown(
    """
    Next we do the same for matches within the competition. Notice how we index in order to get both the teams and the score.
    """
)

st.code(
    """
# Get all available matches
matches = twelve.app_get_matches(selected_competition_id)

# Create dictionary of matches
matches_dict = {
    x['matchId']: f"{x['homeTeam']['name']} {x['homeTeam']['score']}-{x['awayTeam']['score']} {x['awayTeam']['name']}"
    for x in matches
}

# Select match
selected_match_id = st.sidebar.selectbox("Match", matches_dict, format_func=lambda x: matches_dict[x])
    """,
    language="python",
)

st.markdown(
    """
    Now for the main part of the code. We make a button for passes (we could add more buttons here, as in `page_match.py`). This calls the Twelve API to get passes for the selected match, stored in a dataframe `df_passes`. We can filter for goal kicks, throw-ins and passes, and show only passes above a certain xT value (referred to here as "Twelve points"). The remaining code creates the visual.
    """
)

st.code(
    """
# Buttons
selected_sub_nav = st_row_buttons(['Passes'])

if selected_sub_nav == 'Passes':

    # Get match data - passes
    passes = twelve.get_match_passes(selected_match_id)

    # Home team passes
    df_passes = pd.DataFrame(passes['HomeTeamPasses'])
    df_passes = df_passes[df_passes['type'].isin(['goalkick'])]  # throw-in, pass

    # Filter for passes with more than a certain number of Twelve points
    df = df[df['points'] >= 0]

    viz = TwelvePitchVisual("Match passes", "pass types")
    viz.info_text = f"Info text"

    fig, ax = viz.create_pass_visual(
        df_passes['startX'], df_passes['startY'],
        df_passes['endX'], df_passes['endY'],
        df_passes['points'],
    )

    st.columns(3)[0].pyplot(fig, dpi=100, facecolor=fig.get_facecolor(), bbox_inches=None)

    st.write(passes)
    """,
    language="python",
)

st.markdown(
    """
    The last line of the code, `st.write(passes)`, allows us to write out the underlying JSON within the app.

    ### Sharing your app

    You are welcome to save your app as a page in the `twelve-st-community/pages` folder and push to GitHub. Pages saved there will be published on a special community site.

    Twelve: [twelve-st-community on GitHub](https://github.com/twelvefootball/twelve-st-community)

    ---

    ## Interactive preview

    Below is a mocked-up replica of the dashboard the code above produces, so you can see how the sidebar controls, xT filter and pass map fit together before you have Twelve credentials of your own.
    """
)

DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Streamlit Football Dashboard Replica</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/d3@7"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        body {
            font-family: 'Inter', sans-serif;
            background-color: #0e1117;
            color: #fafafa;
            margin: 0;
            overflow: hidden;
        }
        ::-webkit-scrollbar { width: 8px; }
        ::-webkit-scrollbar-track { background: #262730; }
        ::-webkit-scrollbar-thumb { background: #4b4c52; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #6b6c72; }
        .st-select {
            background-color: #262730;
            border: 1px solid #4b4c52;
            color: white;
            border-radius: 0.375rem;
            padding: 0.5rem;
            width: 100%;
            outline: none;
            transition: border-color 0.2s ease-in-out;
            appearance: none;
            background-image: url("data:image/svg+xml,%3csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 20 20'%3e%3cpath stroke='%23888' stroke-linecap='round' stroke-linejoin='round' stroke-width='1.5' d='M6 8l4 4 4-4'/%3e%3c/svg%3e");
            background-position: right 0.5rem center;
            background-repeat: no-repeat;
            background-size: 1.5em 1.5em;
        }
        .st-select:focus { border-color: #ff4b4b; }
        .st-slider {
            -webkit-appearance: none;
            width: 100%;
            height: 4px;
            background: #4b4c52;
            border-radius: 2px;
            outline: none;
        }
        .st-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: #ff4b4b;
            cursor: pointer;
        }
        .pitch-bg { fill: #1e2521; }
        .pitch-lines { stroke: #e0e0e0; stroke-width: 1.5px; fill: none; opacity: 0.5; }
        .pass-arrow { stroke: #00ff88; stroke-width: 2px; fill: none; opacity: 0.8; }
        .pass-head { fill: #00ff88; opacity: 0.8; }
        .pass-start { fill: #ffffff; opacity: 0.5; }
    </style>
</head>
<body class="flex h-screen w-full">

    <aside class="w-80 bg-[#262730] flex flex-col border-r border-[#4b4c52] shadow-lg shrink-0 z-10 overflow-y-auto">
        <div class="p-6 flex flex-col gap-6">
            <div class="flex flex-col gap-2">
                <label class="text-sm font-medium text-gray-300">Competition</label>
                <select id="competition-select" class="st-select">
                    <option value="pl">Premier League</option>
                    <option value="allsvenskan">Allsvenskan</option>
                    <option value="wc" selected>World Cup 2022</option>
                </select>
            </div>

            <div class="flex flex-col gap-2">
                <label class="text-sm font-medium text-gray-300">Match</label>
                <select id="match-select" class="st-select">
                    <option value="arg_fra">Argentina 7-5 France</option>
                    <option value="cro_mor">Croatia 2-1 Morocco</option>
                    <option value="fra_mor">France 2-0 Morocco</option>
                    <option value="eng_fra" selected>England 1-2 France</option>
                    <option value="mor_por">Morocco 1-0 Portugal</option>
                </select>
            </div>

            <hr class="border-[#4b4c52]">

            <div class="flex flex-col gap-2">
                <div class="flex justify-between items-center">
                    <label class="text-sm font-medium text-gray-300">Minimum Twelve Points (xT)</label>
                    <span id="xt-val" class="text-xs text-[#ff4b4b] font-mono font-bold">0.00</span>
                </div>
                <input type="range" id="xt-slider" class="st-slider mt-2" min="-0.05" max="0.10" step="0.01" value="0.00">
                <p class="text-xs text-gray-500 mt-1">Filters passes based on expected threat generated.</p>
            </div>
        </div>
    </aside>

    <main class="flex-1 flex flex-col h-full bg-[#0e1117] overflow-y-auto p-10 relative">
        <div class="max-w-4xl w-full mx-auto flex flex-col gap-6">

            <h1 class="text-4xl font-bold tracking-tight">David plots passes</h1>

            <div class="flex items-center gap-4 border-b border-[#4b4c52] pb-6">
                <button id="btn-passes" class="bg-[#ff4b4b] hover:bg-[#ff6b6b] text-white px-5 py-2 rounded-md font-semibold transition-colors duration-200 shadow-md">
                    Passes
                </button>
                <span class="text-sm text-gray-400">Click to load and render match data</span>
            </div>

            <div class="bg-[#1e2521] border border-[#4b4c52] rounded-xl p-6 shadow-xl flex flex-col items-center">
                <div class="w-full flex justify-between items-center mb-4">
                    <div>
                        <p class="text-xs text-[#00ff88] uppercase tracking-wider font-semibold">pass types</p>
                        <h2 class="text-xl font-bold">Match passes</h2>
                    </div>
                    <div class="text-[#4b4c52] font-black text-xl tracking-widest opacity-50">TWELVE</div>
                </div>

                <div id="pitch-container" class="w-full aspect-[105/68] relative rounded overflow-hidden"></div>

                <div class="w-full flex justify-between items-center mt-4">
                    <p class="text-xs text-gray-400 text-center w-full">Attacking Direction &#10230;</p>
                </div>
                <p class="text-xs text-gray-500 mt-2 text-center">Info text: Showing simulated England progressions vs France</p>
            </div>

            <div class="bg-[#262730] border border-[#4b4c52] rounded-md p-4 mt-4 font-mono text-xs overflow-x-auto text-gray-300">
                <p class="mb-2 text-[#ff4b4b] font-semibold">st.write(df_passes.head())</p>
                <table class="w-full text-left border-collapse">
                    <thead>
                        <tr class="border-b border-[#4b4c52]">
                            <th class="py-1 pr-4">player</th>
                            <th class="py-1 pr-4">startX</th>
                            <th class="py-1 pr-4">startY</th>
                            <th class="py-1 pr-4">endX</th>
                            <th class="py-1 pr-4">endY</th>
                            <th class="py-1 pr-4">points (xT)</th>
                        </tr>
                    </thead>
                    <tbody id="df-output"></tbody>
                </table>
            </div>

        </div>
    </main>

    <script>
        const PITCH_WIDTH = 105;
        const PITCH_HEIGHT = 68;

        const container = d3.select("#pitch-container");

        const mockPasses = [
            { player: "Pickford", startX: 5, startY: 34, endX: 25, endY: 15, points: -0.01 },
            { player: "Maguire", startX: 25, startY: 15, endX: 35, endY: 10, points: 0.02 },
            { player: "Stones", startX: 20, startY: 50, endX: 45, endY: 60, points: 0.03 },
            { player: "Shaw", startX: 45, startY: 60, endX: 75, endY: 62, points: 0.05 },
            { player: "Rice", startX: 30, startY: 34, endX: 60, endY: 34, points: 0.04 },
            { player: "Bellingham", startX: 60, startY: 34, endX: 85, endY: 20, points: 0.08 },
            { player: "Saka", startX: 75, startY: 62, endX: 95, endY: 45, points: 0.09 },
            { player: "Kane", startX: 85, startY: 20, endX: 98, endY: 34, points: 0.07 },
            { player: "Foden", startX: 80, startY: 50, endX: 90, endY: 34, points: 0.06 },
            { player: "Henderson", startX: 50, startY: 25, endX: 70, endY: 15, points: 0.02 },
            { player: "Walker", startX: 35, startY: 10, endX: 65, endY: 8, points: 0.04 }
        ];

        let svg, width, height, xScale, yScale;

        function initPitch() {
            container.selectAll("*").remove();

            const rect = container.node().getBoundingClientRect();
            width = rect.width;
            height = rect.height;

            xScale = d3.scaleLinear().domain([0, PITCH_WIDTH]).range([0, width]);
            yScale = d3.scaleLinear().domain([0, PITCH_HEIGHT]).range([height, 0]);

            svg = container.append("svg")
                .attr("width", width)
                .attr("height", height)
                .style("background-color", "#1e2521");

            drawPitchMarkings();

            svg.append("defs").append("marker")
                .attr("id", "arrowhead")
                .attr("viewBox", "0 -5 10 10")
                .attr("refX", 8)
                .attr("refY", 0)
                .attr("markerWidth", 6)
                .attr("markerHeight", 6)
                .attr("orient", "auto")
                .append("path")
                .attr("d", "M0,-5L10,0L0,5")
                .attr("class", "pass-head");
        }

        function drawPitchMarkings() {
            const lineClass = "pitch-lines";

            svg.append("rect")
                .attr("x", xScale(0)).attr("y", yScale(PITCH_HEIGHT))
                .attr("width", xScale(PITCH_WIDTH) - xScale(0))
                .attr("height", yScale(0) - yScale(PITCH_HEIGHT))
                .attr("class", lineClass);

            svg.append("line")
                .attr("x1", xScale(PITCH_WIDTH/2)).attr("y1", yScale(0))
                .attr("x2", xScale(PITCH_WIDTH/2)).attr("y2", yScale(PITCH_HEIGHT))
                .attr("class", lineClass);

            svg.append("circle")
                .attr("cx", xScale(PITCH_WIDTH/2)).attr("cy", yScale(PITCH_HEIGHT/2))
                .attr("r", xScale(9.15) - xScale(0))
                .attr("class", lineClass);

            svg.append("circle")
                .attr("cx", xScale(PITCH_WIDTH/2)).attr("cy", yScale(PITCH_HEIGHT/2))
                .attr("r", 2)
                .style("fill", "#e0e0e0").style("opacity", 0.5);

            svg.append("rect")
                .attr("x", xScale(0)).attr("y", yScale((PITCH_HEIGHT + 40.32)/2))
                .attr("width", xScale(16.5) - xScale(0))
                .attr("height", yScale((PITCH_HEIGHT - 40.32)/2) - yScale((PITCH_HEIGHT + 40.32)/2))
                .attr("class", lineClass);

            svg.append("rect")
                .attr("x", xScale(PITCH_WIDTH - 16.5)).attr("y", yScale((PITCH_HEIGHT + 40.32)/2))
                .attr("width", xScale(16.5) - xScale(0))
                .attr("height", yScale((PITCH_HEIGHT - 40.32)/2) - yScale((PITCH_HEIGHT + 40.32)/2))
                .attr("class", lineClass);

            svg.append("rect")
                .attr("x", xScale(0)).attr("y", yScale((PITCH_HEIGHT + 18.32)/2))
                .attr("width", xScale(5.5) - xScale(0))
                .attr("height", yScale((PITCH_HEIGHT - 18.32)/2) - yScale((PITCH_HEIGHT + 18.32)/2))
                .attr("class", lineClass);

            svg.append("rect")
                .attr("x", xScale(PITCH_WIDTH - 5.5)).attr("y", yScale((PITCH_HEIGHT + 18.32)/2))
                .attr("width", xScale(5.5) - xScale(0))
                .attr("height", yScale((PITCH_HEIGHT - 18.32)/2) - yScale((PITCH_HEIGHT + 18.32)/2))
                .attr("class", lineClass);

            svg.append("circle").attr("cx", xScale(11)).attr("cy", yScale(PITCH_HEIGHT/2)).attr("r", 2).style("fill", "#e0e0e0").style("opacity", 0.5);
            svg.append("circle").attr("cx", xScale(PITCH_WIDTH - 11)).attr("cy", yScale(PITCH_HEIGHT/2)).attr("r", 2).style("fill", "#e0e0e0").style("opacity", 0.5);
        }

        function renderPasses() {
            svg.selectAll(".pass-group").remove();

            const minPoints = parseFloat(document.getElementById("xt-slider").value);
            const filteredPasses = mockPasses.filter(p => p.points >= minPoints);

            const passGroup = svg.append("g").attr("class", "pass-group");

            filteredPasses.forEach(pass => {
                passGroup.append("line")
                    .attr("x1", xScale(pass.startX))
                    .attr("y1", yScale(pass.startY))
                    .attr("x2", xScale(pass.endX))
                    .attr("y2", yScale(pass.endY))
                    .attr("class", "pass-arrow")
                    .attr("marker-end", "url(#arrowhead)");

                passGroup.append("circle")
                    .attr("cx", xScale(pass.startX))
                    .attr("cy", yScale(pass.startY))
                    .attr("r", 3)
                    .attr("class", "pass-start");
            });

            const tbody = document.getElementById("df-output");
            tbody.innerHTML = "";
            filteredPasses.slice(0, 5).forEach(pass => {
                const tr = document.createElement("tr");
                tr.className = "border-b border-[#4b4c52] opacity-80 hover:opacity-100";
                tr.innerHTML = `
                    <td class="py-1">${pass.player}</td>
                    <td class="py-1">${pass.startX.toFixed(1)}</td>
                    <td class="py-1">${pass.startY.toFixed(1)}</td>
                    <td class="py-1">${pass.endX.toFixed(1)}</td>
                    <td class="py-1">${pass.endY.toFixed(1)}</td>
                    <td class="py-1 font-bold ${pass.points > 0 ? 'text-[#00ff88]' : 'text-gray-400'}">${pass.points.toFixed(3)}</td>
                `;
                tbody.appendChild(tr);
            });
        }

        window.addEventListener("resize", () => {
            initPitch();
            renderPasses();
        });

        document.getElementById("btn-passes").addEventListener("click", () => {
            renderPasses();
        });

        document.getElementById("xt-slider").addEventListener("input", (e) => {
            document.getElementById("xt-val").innerText = parseFloat(e.target.value).toFixed(2);
            renderPasses();
        });

        initPitch();
    </script>
</body>
</html>
"""

components.html(DASHBOARD_HTML, height=800, scrolling=True)

st.markdown("---")
if st.button("Back to Course Content"):
    st.switch_page("pages/02_Course_Content.py")
