from pydantic import BaseModel,Field,field_validator
from typing import Annotated,Literal

class churn_input(BaseModel):
    age:Annotated[int,Field(...,gt=0,lt=120,description='age of user')]
    watch_hours:Annotated[float,Field(...,gt=0,description='watch_hours')]
    last_login_days:Annotated[int,Field(...,description='last_login_days')]
    monthly_fee:Annotated[float,Field(...,description='month_fees')]
    avg_watch_time_per_day:Annotated[float,Field(...,description='avg_watch_time_per_day')]
    gender:Annotated[Literal['male','female'],Field(...,description='gender_of_user')]
    subscription_type:Annotated[str,Field(...,description='subscription_type')]

    @field_validator('subscription_type')
    @classmethod
    def normalize_subscription_type(cls,v:str)->str:
        v=v.strip().title()
        return v

