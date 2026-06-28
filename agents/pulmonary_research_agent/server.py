import logging

import agentc
import agentc_langgraph.state
import fastapi
import langchain_core.messages
import pydantic

from graph import PulmonaryResearcher

app = fastapi.FastAPI()

# The following is shared across sessions for a single worker.
catalog = agentc.Catalog()
checkpointer = agentc_langgraph.state.CheckpointSaver(create_if_not_exists=True)
span = catalog.Span(name="PulmonaryResearchAPI")
#researcher = PulmonaryResearcher(catalog=catalog, span=span) unused??

logging.basicConfig(
    filename='app.log',
)
logger = logging.getLogger("cko")
logger.setLevel(logging.INFO)

class ResearchRequest(pydantic.BaseModel):
    """Request model for pulmonary research endpoint"""

    session_id: str
    patient_id: str
    question: str
    enable_tracing: bool = True


class ResearchResponse(pydantic.BaseModel):
    """Response model for pulmonary research endpoint"""

    patient_id: str
    patient_name: str | None
    condition: str | None
    question: str
    papers: list[dict]
    answer: str | None
    error: str | None = None


@app.post("/research", response_model=ResearchResponse)
async def research(req: ResearchRequest):
    """
    Perform pulmonary research for a patient's condition.

    Args:
        req: Research request with patient_id and clinical question

    Returns:
        Research results with papers and clinical summary
    """
    try:
        request_span = span.new(
            name="PulmonaryResearcher.invoke",
            agent="pulmonary_research_agent",
            endpoint="POST /research",
            patient_id=str(req.patient_id),
            #session_id=str(req.session_id), # do not put session_id here as it also comes from content
            #request_id=str(req.session_id),
        )

        # Build starting state
        input_state = PulmonaryResearcher.build_starting_state(patient_id=req.patient_id, question=req.question)

        # Add the question as a human message
        input_state["messages"].append(
            langchain_core.messages.HumanMessage(
                content=f'{{"patient_id": "{req.patient_id}", "question": "{req.question}"}}'
            )
        )

        # Configure session
        config = {"configurable": {"thread_id": f"{req.patient_id}/{req.session_id}"}}

        # Invoke the agent
        # if this request_span has a session_id, the call will fail as the session_id is already in the content
        result = PulmonaryResearcher(catalog=catalog, span=request_span).invoke(input=input_state, config=config)

        # Build response
        return ResearchResponse(
            patient_id=result.get("patient_id", req.patient_id),
            patient_name=result.get("patient_name"),
            condition=result.get("condition"),
            question=result.get("question", req.question),
            papers=result.get("papers", []),
            answer=result.get("answer"),
            error=None,
        )

    except Exception as e:
        logger.exception("Error performing pulmonary research {str(e)}")
        return ResearchResponse(
            patient_id=req.patient_id,
            patient_name=None,
            condition=None,
            question=req.question,
            papers=[],
            answer=None,
            error=str(e),
        )


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy", "service": "pulmonary-research-agent"}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    # Add the project root to sys.path to ensure 'backend' and 'graph' can be imported
    # regardless of how the script is launched.
    root_path = str(Path(__file__).resolve().parent.parent.parent)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
