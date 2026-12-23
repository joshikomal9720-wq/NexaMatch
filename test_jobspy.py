
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# Start the JobSpy MCP server
server = StdioServerParameters(
    command=r"C:\Users\joshi\.local\bin\uvx.exe",
    args=[
        "--from",
        "mcp-jobspy==1.4.1",
        "mcp-jobspy"
    ],
)


async def main():
    try:
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:

                # Initialize connection
                await session.initialize()
                print("Connected to JobSpy successfully!")

                # Search for jobs
                search_result = await session.call_tool(
                    "search_jobs",
                    arguments={
                        "search_term": "Data Analyst",
                        "location": "India",
                        "site_name": ["naukri"],
                        "results_wanted": 3,
                    },
                )

                search_data = json.loads(
                    search_result.content[0].text
                )

                print("\nJOB SEARCH RESULTS:")
                print(json.dumps(search_data, indent=2))

                # Retrieve details for the first job
                jobs = search_data.get("jobs", [])

                if jobs:
                    search_id = search_data["search_id"]
                    job_id = jobs[0]["id"]

                    details_result = await session.call_tool(
                        "get_job_details",
                        arguments={
                            "search_id": search_id,
                            "job_ids": [job_id],
                        },
                    )

                    details_data = json.loads(
                        details_result.content[0].text
                    )

                    print("\nFIRST JOB DETAILS:")
                    print(json.dumps(details_data, indent=2))

                else:
                    print("\nNo jobs found for this search.")

    except Exception as error:
        print("\nJOBSPY CONNECTION FAILED:")
        print(type(error).__name__, error)


if __name__ == "__main__":
    asyncio.run(main())
